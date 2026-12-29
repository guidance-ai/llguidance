use lazy_static::lazy_static;
use llguidance::{
    api::TopLevelGrammar,
    earley::SlicedBiasComputer,
    toktrie::{
        ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
    },
    CommitResult, Constraint, Matcher, ParserFactory, TokenParser,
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

type CustomTokenizeCallback = Box<dyn Fn(&TokTrie, &[u8]) -> Vec<TokenId> + Send + Sync>;

struct CustomCallbackEnv {
    trie: TokTrie,
    cb: CustomTokenizeCallback,
}

impl TokenizerEnv for CustomCallbackEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        (self.cb)(&self.trie, s)
    }
}

fn run_constraint_to_completion(mut constraint: Constraint, prompt: Vec<TokenId>) -> Vec<TokenId> {
    let mut emitted = constraint.process_prompt(prompt);
    while !constraint.has_pending_stop() {
        let mask = constraint.compute_mask().unwrap();
        if mask.is_stop() {
            break;
        }
        let tok = mask
            .sample_mask
            .as_ref()
            .unwrap()
            .first_bit_set()
            .expect("expected at least one allowed token") as TokenId;
        let CommitResult { stop, .. } = constraint.commit_token(Some(tok)).unwrap();
        emitted.push(tok);
        if stop {
            break;
        }
    }
    emitted
}

#[test]
fn test_process_prompt_exact_fallback_and_uncovered_pending() {
    // Case 1: Vocab has {a, ab, bc, " abc", \xff<eos>} (no "c").
    // Greedy fallback picks "ab" and skips "c", while exact DP finds "a" + "bc".
    let words: Vec<Vec<u8>> = vec![
        b"a".to_vec(),         // 0
        b"ab".to_vec(),        // 1
        b"bc".to_vec(),        // 2
        b" abc".to_vec(),      // 3 (SentencePiece-style leading space)
        b"\xff<eos>".to_vec(), // 4
    ];
    let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, 4), &words);
    let env: TokEnv = Arc::new(CustomCallbackEnv {
        trie: trie.clone(),
        cb: Box::new(|_, s| if s == b"abc" { vec![3] } else { vec![] }),
    });
    let factory = ParserFactory::new_simple(&env).unwrap();
    let grm = TopLevelGrammar::from_regex("abc");
    let constraint = Constraint::new(factory.create_parser(grm).unwrap());
    let emitted = run_constraint_to_completion(constraint, vec![]);
    assert_eq!(emitted, vec![0, 2]);
    assert_eq!(trie.decode(&emitted), b"abc");

    // Case 2: Vocab has {a, ab, " abc", \xff<eos>} (neither "bc" nor "c" exists).
    // No exact ordinary encoding of "abc" exists, so process_prompt([]) must keep
    // "abc" pending rather than emitting "ab" and falsely reporting completion.
    let words_incomplete: Vec<Vec<u8>> = vec![
        b"a".to_vec(),         // 0
        b"ab".to_vec(),        // 1
        b" abc".to_vec(),      // 2
        b"\xff<eos>".to_vec(), // 3
    ];
    let trie_inc = TokTrie::from(
        &TokRxInfo::new(words_incomplete.len() as u32, 3),
        &words_incomplete,
    );
    let env_inc: TokEnv = Arc::new(CustomCallbackEnv {
        trie: trie_inc.clone(),
        cb: Box::new(|_, s| if s == b"abc" { vec![2] } else { vec![] }),
    });
    let factory_inc = ParserFactory::new_simple(&env_inc).unwrap();
    let grm_inc = TopLevelGrammar::from_regex("abc");
    let mut constraint_inc = Constraint::new(factory_inc.create_parser(grm_inc).unwrap());
    let res_prompt = constraint_inc.process_prompt(vec![]);
    assert!(
        res_prompt.is_empty(),
        "uncovered literal must not be partially emitted into prompt"
    );
    assert!(
        !constraint_inc.has_pending_stop(),
        "parser must not report completion when literal bytes remain uncovered"
    );
    let mask = constraint_inc.compute_mask().unwrap();
    assert!(!mask.is_stop());
    let allowed = mask.sample_mask.as_ref().unwrap();
    assert!(allowed.is_allowed(0));
    assert!(allowed.is_allowed(1));
    // Committing "ab" leaves "c" uncovered, which must stop with NoExtensionBias
    // rather than accepting.
    constraint_inc.commit_token(Some(1)).unwrap();
    assert!(!constraint_inc.has_pending_stop());
    let mask_after_ab = constraint_inc.compute_mask().unwrap();
    assert!(mask_after_ab.is_stop());
    assert_eq!(
        constraint_inc.parser.stop_reason(),
        llguidance::api::StopReason::NoExtensionBias
    );
}

#[test]
fn test_ff_tokens_literal_special_normalization_and_empty_ids() {
    // 1. Literal special token spelling ("Test<eos>Test") + SentencePiece "▁Test" mismatch.
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let tok_test = words.len() as TokenId;
    words.push(b"Test".to_vec());
    let tok_sp_test = words.len() as TokenId;
    words.push(b" Test".to_vec());
    let eos_id = words.len() as TokenId;
    words.push(b"\xff<eos>".to_vec());

    let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, eos_id), &words);
    let env: TokEnv = Arc::new(CustomCallbackEnv {
        trie: trie.clone(),
        cb: Box::new(move |t, s| {
            if let Some(pos) = s.windows(5).position(|w| w == b"<eos>") {
                let mut out = t.greedy_tokenize(&s[..pos]);
                out.push(eos_id);
                out.extend(t.greedy_tokenize(&s[pos + 5..]));
                out
            } else if s == "Test▁Test".as_bytes() {
                vec![tok_test, tok_sp_test]
            } else {
                t.greedy_tokenize(s)
            }
        }),
    });
    let factory = ParserFactory::new_simple(&env).unwrap();

    for literal in ["Test<eos>Test", "Test▁Test"] {
        let grm = TopLevelGrammar::from_regex(literal);
        let mut constraint = Constraint::new(factory.create_parser(grm).unwrap());
        constraint.start_without_prompt();
        let mut emitted = Vec::new();
        while !constraint.has_pending_stop() {
            let mask = constraint.compute_mask().unwrap();
            if mask.is_stop() {
                break;
            }
            let tok = mask.sample_mask.as_ref().unwrap().first_bit_set().unwrap() as TokenId;
            let CommitResult { stop, .. } = constraint.commit_token(Some(tok)).unwrap();
            emitted.push(tok);
            if stop {
                break;
            }
        }
        assert!(constraint.parser.error_message().is_none());
        assert!(!emitted.contains(&eos_id));
        assert_eq!(trie.decode(&emitted), literal.as_bytes());
    }

    // 2. Empty trie entry (ID 0) returned by callback is rejected rather than emitted.
    let empty_words: Vec<Vec<u8>> = vec![
        b"".to_vec(),          // 0: empty
        b"a".to_vec(),         // 1
        b"\xff<eos>".to_vec(), // 2
    ];
    let empty_trie = TokTrie::from(&TokRxInfo::new(empty_words.len() as u32, 2), &empty_words);
    let empty_env: TokEnv = Arc::new(CustomCallbackEnv {
        trie: empty_trie.clone(),
        cb: Box::new(|_, _| vec![0, 1]),
    });
    let empty_factory = ParserFactory::new_simple(&empty_env).unwrap();
    let grm = TopLevelGrammar::from_regex("a");
    let constraint = Constraint::new(empty_factory.create_parser(grm).unwrap());
    let emitted = run_constraint_to_completion(constraint, vec![]);
    assert_eq!(emitted, vec![1]);
    assert_eq!(empty_trie.decode_raw(&emitted), b"a");
}

#[test]
fn test_phi_normalization_mismatch_preserves_suffix_tokens() {
    let input = "▁Test a pencil.";
    let tok_env = PARSER_FACTORY_PHI.tok_env();
    let trie = tok_env.tok_trie();
    let cb_tokens = tok_env.tokenize_bytes(input.as_bytes());
    // Confirm the encoder's canonical tokens for " pencil." survive intact.
    let pencil_suffix: Vec<TokenId> = cb_tokens
        .iter()
        .rev()
        .take_while(|&&t| !trie.is_special_token(t) && trie.token(t) != b" Test")
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    assert!(!pencil_suffix.is_empty());

    let grm = TopLevelGrammar::from_regex(&regex_escape_literal(input));
    let mut parser = PARSER_FACTORY_PHI.create_parser(grm).unwrap();
    parser.start_without_prompt();
    let ff = parser.compute_ff_tokens();
    assert_eq!(trie.decode(&ff), input.as_bytes());
    // Ensure the test is non-trivial: greedy tokenization of the suffix differs
    // from the encoder's canonical tokens.
    assert_ne!(
        trie.greedy_tokenize(&trie.decode(&pencil_suffix)),
        pencil_suffix
    );
    assert!(
        ff.ends_with(&pencil_suffix),
        "expected ff_tokens {:?} ({}) to preserve encoder suffix {:?} ({})",
        ff,
        trie.tokens_dbg(&ff),
        pencil_suffix,
        trie.tokens_dbg(&pencil_suffix),
    );
}

#[test]
fn test_llama_literal_special_token_grammar_and_marker_compat() {
    let tok_env = PARSER_FACTORY.tok_env();
    let trie = tok_env.tok_trie();
    let eot_id = trie.get_special_token("<|eot_id|>").unwrap();

    // tokenize_bytes_marker retains existing behavior for tokenize_partial.
    let (marker_toks, marker_fixed) = tok_env.tokenize_bytes_marker(b"<|eot_id|>");
    assert_eq!(marker_toks, vec![eot_id]);
    assert_eq!(marker_fixed, 1);

    // Literal grammar bytes containing "<|eot_id|>" decode as ordinary tokens.
    let literal = "Test<|eot_id|>Test";
    let grm = TopLevelGrammar::from_regex(&regex_escape_literal(literal));
    let mut constraint = Constraint::new(PARSER_FACTORY.create_parser(grm).unwrap());
    constraint.start_without_prompt();
    let mut emitted = Vec::new();
    while !constraint.has_pending_stop() {
        let mask = constraint.compute_mask().unwrap();
        if mask.is_stop() {
            break;
        }
        let tok = mask.sample_mask.as_ref().unwrap().first_bit_set().unwrap() as TokenId;
        let CommitResult { stop, .. } = constraint.commit_token(Some(tok)).unwrap();
        emitted.push(tok);
        if stop {
            break;
        }
    }
    assert!(constraint.parser.error_message().is_none());
    assert!(!emitted.contains(&eot_id));
    assert_eq!(trie.decode(&emitted), literal.as_bytes());
}

#[test]
fn test_process_prompt_boundary_token_uncovered_standalone_and_reset() {
    // Case 1: Prompt `p`, grammar `a`, vocab `{p, pa, ?, EOS}` (no standalone `a`).
    // Callback encodes `pa` exactly but substitutes `?` for standalone `a`.
    let words: Vec<Vec<u8>> = vec![
        b"p".to_vec(),         // 0
        b"pa".to_vec(),        // 1
        b"?".to_vec(),         // 2
        b"\xff<eos>".to_vec(), // 3
    ];
    let tok_p = 0;
    let tok_pa = 1;
    let tok_q = 2;
    let trie = TokTrie::from(&TokRxInfo::new(words.len() as u32, 3), &words);
    let env: TokEnv = Arc::new(CustomCallbackEnv {
        trie: trie.clone(),
        cb: Box::new(move |_, s| match s {
            b"pa" => vec![tok_pa],
            b"a" => vec![tok_q],
            b"p" => vec![tok_p],
            _ => vec![],
        }),
    });
    let factory = ParserFactory::new_simple(&env).unwrap();
    let grm = TopLevelGrammar::from_regex("a");
    let mut constraint = Constraint::new(factory.create_parser(grm).unwrap());

    // `pa` spans the prompt/grammar boundary and standalone `a` cannot be
    // encoded, so `pa` must be pulled out of `res_prompt` with `p` kept in
    // `grm_prefix` and `a` left pending for healing.
    let res_prompt = constraint.process_prompt(vec![tok_p]);
    assert!(res_prompt.is_empty());
    assert!(!constraint.parser.is_accepting());
    assert_eq!(constraint.parser.final_bytes(), b"");

    // `reset()` immediately after `process_prompt` must leave the parser unaccepted.
    constraint.parser.reset().unwrap();
    assert!(!constraint.parser.is_accepting());
    assert_eq!(constraint.parser.final_bytes(), b"");

    // Healing emits `pa` (`p` from `grm_prefix` + `a` from grammar).
    let mask = constraint.compute_mask().unwrap();
    assert!(!mask.is_stop());
    let tok = mask.sample_mask.as_ref().unwrap().first_bit_set().unwrap() as TokenId;
    assert_eq!(tok, tok_pa);
    constraint.commit_token(Some(tok)).unwrap();
    assert!(constraint.parser.is_accepting());
    assert_eq!(constraint.parser.final_bytes(), b"a");

    // `reset()` after healing `pa` must also clear the match cleanly.
    constraint.parser.reset().unwrap();
    assert!(!constraint.parser.is_accepting());
    assert_eq!(constraint.parser.final_bytes(), b"");

    // Case 2: Prompt `[x, p]`, grammar `ab`, vocab `{x, p, pa, b, ?, EOS}`.
    // `res_prompt` initially has `[x, pa, b]`; both `pa` and following `b` must
    // be pulled out while keeping `x` in `res_prompt` and `p` in `grm_prefix`.
    let words2: Vec<Vec<u8>> = vec![
        b"x".to_vec(),         // 0
        b"p".to_vec(),         // 1
        b"pa".to_vec(),        // 2
        b"b".to_vec(),         // 3
        b"?".to_vec(),         // 4
        b"\xff<eos>".to_vec(), // 5
    ];
    let (tok_x, tok_p2, tok_pa2, tok_b, tok_q2) = (0, 1, 2, 3, 4);
    let trie2 = TokTrie::from(&TokRxInfo::new(words2.len() as u32, 5), &words2);
    let env2: TokEnv = Arc::new(CustomCallbackEnv {
        trie: trie2.clone(),
        cb: Box::new(move |_, s| match s {
            b"xpab" => vec![tok_x, tok_pa2, tok_b],
            b"pab" => vec![tok_pa2, tok_b],
            b"ab" => vec![tok_q2, tok_b],
            _ => vec![],
        }),
    });
    let factory2 = ParserFactory::new_simple(&env2).unwrap();
    let grm2 = TopLevelGrammar::from_regex("ab");
    let mut constraint2 = Constraint::new(factory2.create_parser(grm2).unwrap());

    let res_prompt2 = constraint2.process_prompt(vec![tok_x, tok_p2]);
    assert_eq!(res_prompt2, vec![tok_x]);
    assert!(!constraint2.parser.is_accepting());
    assert_eq!(constraint2.parser.final_bytes(), b"");

    let mut emitted = Vec::new();
    while !constraint2.has_pending_stop() {
        let mask = constraint2.compute_mask().unwrap();
        if mask.is_stop() {
            break;
        }
        let tok = mask.sample_mask.as_ref().unwrap().first_bit_set().unwrap() as TokenId;
        let CommitResult { stop, .. } = constraint2.commit_token(Some(tok)).unwrap();
        emitted.push(tok);
        if stop {
            break;
        }
    }
    assert_eq!(emitted, vec![tok_pa2, tok_b]);
    assert!(constraint2.parser.is_accepting());
    assert_eq!(constraint2.parser.final_bytes(), b"ab");

    constraint2.parser.reset().unwrap();
    assert!(!constraint2.parser.is_accepting());
    assert_eq!(constraint2.parser.final_bytes(), b"");
}

fn regex_escape_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}
