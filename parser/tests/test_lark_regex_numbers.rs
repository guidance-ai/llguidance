use llg_test_utils::{lark_err_test, lark_str_test_many_quiet};
use llguidance::api::RegexExt;
use rstest::rstest;
use serde_json::{json, Value};

fn grammar(keyword: &str, schema: &Value) -> String {
    format!("start: {keyword} {schema}")
}

#[rstest]
#[case::integer(json!({"type": "integer"}), &["0", "-7", "123456789"], &["01", "+1", "1.5", "1e3", "FINAL_REJECT:-"])]
#[case::integer_range(json!({"type": "integer", "minimum": 1, "maximum": 7}), &["1", "7"], &["0", "8", "-1", "10"])]
#[case::full_i64_range(
    json!({"type": "integer", "minimum": i64::MIN, "maximum": i64::MAX}),
    &["-9223372036854775808", "0", "9223372036854775807"],
    &["-9223372036854775809", "9223372036854775808"]
)]
#[case::minimum_i64_min(
    json!({"type": "integer", "minimum": i64::MIN}),
    &["-9223372036854775808", "10000000000000000000"],
    &["-9223372036854775809"]
)]
#[case::minimum_i64_max(
    json!({"type": "integer", "minimum": i64::MAX}),
    &["9223372036854775807", "9999999999999999999", "10000000000000000000"],
    &["FINAL_REJECT:9223372036854775806"]
)]
#[case::maximum_i64_min(
    json!({"type": "integer", "maximum": i64::MIN}),
    &["-9223372036854775808", "-10000000000000000000"],
    &["FINAL_REJECT:-9223372036854775807"]
)]
#[case::exact_large_inclusive(
    json!({"type": "integer", "minimum": 1_i64 << 53, "maximum": (1_i64 << 53) + 2}),
    &["9007199254740992", "9007199254740993", "9007199254740994"],
    &["9007199254740991", "9007199254740995"]
)]
#[case::exact_large_exclusive(
    json!({"type": "integer", "exclusiveMaximum": 1_i64 << 53}),
    &["9007199254740991"],
    &["9007199254740992"]
)]
#[case::integer_exclusive_multiple(json!({"type": "integer", "exclusiveMinimum": 0, "multipleOf": 10}), &["10", "2500"], &["0", "-10", "FINAL_REJECT:15"])]
#[case::integer_draft4_exclusive(json!({"type": "integer", "minimum": 0, "exclusiveMinimum": true}), &["1"], &["0"])]
#[case::number(json!({"type": "number"}), &["0", "-0.5", "3.25", "1e3", "2E-7"], &["FINAL_REJECT:1.", ".5", "+1", "01"])]
#[case::nonnegative(json!({"type": "number", "minimum": 0}), &["1e-06", "-0.00E+2"], &["-1e-06", "FINAL_REJECT:1e-"])]
#[case::positive(json!({"type": "number", "exclusiveMinimum": 0}), &["0.01e+3", "12E4"], &["0e3", "-1e2"])]
#[case::nonpositive(json!({"type": "number", "maximum": 0}), &["-1e-06", "0E-2"], &["1e-06", "FINAL_REJECT:-1E"])]
#[case::negative(json!({"type": "number", "exclusiveMaximum": 0}), &["-0.01E+3", "-12e4"], &["-0.0e-3", "1e2"])]
#[case::zero_only(json!({"type": "number", "minimum": 0, "maximum": 0}), &["0e2", "-0.0E-1"], &["1e-9", "-0.01e4"])]
#[case::towards_zero(json!({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10}), &["1e-3", "9E+00"], &["0e-3", "1e1", "9e+01"])]
#[case::across_zero(json!({"type": "number", "minimum": -2, "maximum": 3}), &["-2E-3", "3e-1"], &["-2e1", "3e+2"])]
#[case::away_from_zero(json!({"type": "number", "minimum": 1}), &["1e3", "1E-0"], &["1e-1", "1e-01"])]
#[case::negative_maximum(json!({"type": "number", "maximum": -1}), &["-1e+3"], &["-1e-1"])]
#[case::finite_positive(json!({"type": "number", "minimum": 1, "maximum": 2}), &["2e0"], &["1e-1", "2e1"])]
#[case::number_range(json!({"type": "number", "minimum": -17.3, "maximum": 33.721}), &["-17.3", "0", "33.7", "33.721"], &["-17.31", "33.7211", "34"])]
#[case::number_exclusive(json!({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}), &["0.5", "0.999"], &["FINAL_REJECT:0", "1", "-0.5"])]
#[case::number_multiple(json!({"type": "number", "multipleOf": 0.5}), &["0", "1.5", "-2"], &["1.25"])]
fn numbers_match_like_json(
    #[case] schema: Value,
    #[case] valid: &[&str],
    #[case] invalid: &[&str],
) {
    for keyword in ["%json", "%regex"] {
        lark_str_test_many_quiet(&grammar(keyword, &schema), valid, invalid);
    }
}

#[rstest]
#[case::unbounded(json!({}), true)]
#[case::nonnegative(json!({"minimum": 0}), true)]
#[case::nonpositive(json!({"maximum": 0}), true)]
#[case::zero_only(json!({"minimum": 0, "maximum": 0}), true)]
#[case::nonnegative_range(json!({"minimum": 0, "maximum": 10}), true)]
#[case::straddling_zero(json!({"minimum": -10, "maximum": 10}), true)]
#[case::fractional_minimum(json!({"minimum": -0.5}), true)]
#[case::fractional_exclusive_minimum(json!({"exclusiveMinimum": -0.5}), true)]
#[case::fractional_maximum(json!({"maximum": 0.5}), true)]
#[case::fractional_exclusive_maximum(json!({"exclusiveMaximum": 0.5}), true)]
#[case::integer_multiple(json!({"minimum": 0, "multipleOf": 3}), true)]
#[case::fractional_multiple(json!({"minimum": 0, "multipleOf": 0.5}), true)]
#[case::positive_minimum(json!({"minimum": 1}), false)]
#[case::negative_maximum(json!({"maximum": -1}), false)]
#[case::positive_fractional_minimum(json!({"minimum": 0.5}), false)]
#[case::negative_fractional_maximum(json!({"maximum": -0.5}), false)]
#[case::exclusive_minimum(json!({"exclusiveMinimum": 0}), false)]
#[case::exclusive_maximum(json!({"exclusiveMaximum": 0}), false)]
fn integer_negative_zero(#[case] mut schema: Value, #[case] zero_in_range: bool) {
    schema["type"] = json!("integer");
    for keyword in ["%json", "%regex"] {
        let grammar = grammar(keyword, &schema);
        // Keep the spelling intact: serde_json normalizes integer -0 to -0.0.
        for zero in ["0", "-0"] {
            llg_test_utils::lark_str_test(&grammar, zero_in_range, zero, true);
        }
    }
}

#[rstest]
#[case::empty_integer_range(json!({"type": "integer", "minimum": 5, "maximum": 1}), "Unsatisfiable schema")]
#[case::no_integer_in_range(json!({"type": "integer", "minimum": 1.2, "maximum": 1.8}), "contains no integer values")]
#[case::multiple_of_too_precise(json!({"type": "number", "multipleOf": 0.12345678912}), "too many digits")]
#[case::null_minimum(json!({"type": "integer", "minimum": null}), "Expected f64 for 'minimum'")]
#[case::string_minimum(json!({"type": "integer", "minimum": "1"}), "Expected f64 for 'minimum'")]
#[case::null_multiple_of(json!({"type": "number", "multipleOf": null}), "Expected f64 for 'multipleOf'")]
fn number_errors_match_json(#[case] schema: Value, #[case] error: &str) {
    for keyword in ["%json", "%regex"] {
        lark_err_test(&grammar(keyword, &schema), error);
    }
}

#[rstest]
#[case::excluded(r#"%regex {"type": "integer", "minimum": 1, "maximum": 7} & ~/7/"#, &["1", "6"], &["7", "0"])]
#[case::concatenated(r#""(" %regex {"type": "number", "maximum": 1} ")""#, &["(0.5)", "(-3)"], &["(2)", "FINAL_REJECT:(0.5"])]
fn numbers_are_terminals(#[case] terminal: &str, #[case] valid: &[&str], #[case] invalid: &[&str]) {
    lark_str_test_many_quiet(&format!("start: VALUE\nVALUE: {terminal}"), valid, invalid);
}

#[rstest]
#[case::substring(json!({"substring_words": "a b"}), &["a b"])]
#[case::number(json!({"type": "integer", "maximum": 7}), &["7"])]
fn serialized_regexes_compile_again(#[case] regex: Value, #[case] valid: &[&str]) {
    let regex: RegexExt = serde_json::from_value(regex).unwrap();
    let serialized = serde_json::to_value(&regex).unwrap();
    lark_str_test_many_quiet(&grammar("%regex", &serialized), valid, &[]);
}

#[rstest]
#[case::unsupported_type(json!({"type": "boolean"}), "unsupported %regex type")]
#[case::unknown_keyword(json!({"type": "integer", "foo": 1}), "unknown field `foo`")]
#[case::keyword_without_type(json!({"minimum": 1}), "requires \"type\"")]
#[case::keyword_with_substring(json!({"substring_words": "a b", "minimum": 1}), "requires \"type\"")]
#[case::mixed_with_substring(json!({"type": "integer", "substring_words": "a b"}), "only one field can be set on %regex")]
fn invalid_number_regexes_are_rejected(#[case] schema: Value, #[case] error: &str) {
    lark_err_test(&grammar("%regex", &schema), error);
}
