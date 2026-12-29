// This is for testing anyOf and allOf in JSON schema

use lazy_static::lazy_static;
use rstest::*;
use serde_json::{json, Value};

use llg_test_utils::{json_err_test, json_schema_check, NumericBounds};

const DRAFT7: &str = "http://json-schema.org/draft-07/schema#";
const DRAFT2020: &str = "https://json-schema.org/draft/2020-12/schema";

#[rstest]
#[case::draft4("http://json-schema.org/draft-04/schema#", true)]
#[case::draft6("http://json-schema.org/draft-06/schema#", true)]
#[case::draft7(DRAFT7, true)]
#[case::draft2019("https://json-schema.org/draft/2019-09/schema", false)]
#[case::draft2020(DRAFT2020, false)]
fn ref_siblings_by_draft(#[case] draft: &str, #[case] ignore_siblings: bool) {
    let schema = json!({
        "$schema": draft,
        "definitions": {"score": {"type":"integer", "minimum": 1}},
        "allOf": [{"minimum": 2, "$ref": "#/definitions/score", "maximum": 3}]
    });
    json_schema_check(&schema, &json!(0), false);
    json_schema_check(&schema, &json!(1), ignore_siblings);
    json_schema_check(&schema, &json!(2), true);
    json_schema_check(&schema, &json!(4), ignore_siblings);
}

#[cfg(feature = "referencing")]
#[rstest]
#[case::legacy_to_modern(true)]
#[case::modern_to_legacy(false)]
fn ref_siblings_in_another_draft(#[case] modern_target: bool) {
    let legacy = (DRAFT7, "definitions");
    let modern = (DRAFT2020, "$defs");
    let ((source, defs), (target, inner)) = if modern_target {
        (legacy, modern)
    } else {
        (modern, legacy)
    };
    let schema = json!({
        "$schema": source,
        defs: {"resource": {
            "$id": "https://example.com/other",
            "$schema": target,
            inner: {
                "string": {"type": "string"},
                "entry": {"$ref": format!("https://example.com/other#/{inner}/string"), "maxLength": 1}
            }
        }},
        "allOf": [{"$ref": format!("https://example.com/other#/{inner}/entry")}]
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), !modern_target);
    json_schema_check(&schema, &json!(42), false);
}

#[rstest]
#[case::legacy_to_modern(DRAFT7, DRAFT2020)]
#[case::modern_to_legacy(DRAFT2020, DRAFT7)]
fn local_ref_siblings_by_target_draft(#[case] source: &str, #[case] target: &str) {
    let mut schema = json!({
        "$schema": source,
        "definitions": {
            "string": {"type": "string"},
            "root": {"$ref": "#/definitions/string", "maxLength": 1},
            "back": {"$schema": target, "$ref": "#/definitions/root"},
            "direct": {"$schema": target, "$ref": "#/definitions/string", "maxLength": 1},
            "array": {"allOf": [{"$schema": target, "additionalProperties": {
                "$ref": "#/definitions/string", "maxLength": 1
            }}]},
            "nested": {"$schema": target, "properties": {
                "entry": {"$ref": "#/definitions/string", "maxLength": 1}
            }}
        }
    });
    for (path, draft) in [
        ("direct", target),
        ("nested/properties/entry", target),
        ("array/allOf/0/additionalProperties", target),
        ("back", source),
    ] {
        schema["allOf"] = json!([{"$ref": format!("#/definitions/{path}")}]);
        json_schema_check(&schema, &json!("a"), true);
        json_schema_check(&schema, &json!("ab"), draft == DRAFT7);
    }
}

#[rstest]
#[case::annotation("default", "https://example.com/data")]
#[case::extension("x-extra", DRAFT7)]
fn local_ref_ignores_drafts_in_data(#[case] key: &str, #[case] data_draft: &str) {
    let mut schema = json!({
        "$schema": DRAFT2020,
        "$defs": {"string": {"type":"string"}},
        key: {"$schema": data_draft, "properties": {
            "target": {"$ref": "#/$defs/string", "maxLength": 1}
        }},
        "$ref": format!("#/{key}/properties/target")
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), false);
    schema[key]["properties"]["target"]["$schema"] = json!(DRAFT7);
    json_schema_check(&schema, &json!("ab"), true);
}

#[rstest]
#[case::modern_extension(DRAFT7, DRAFT2020)]
#[case::legacy_extension(DRAFT2020, DRAFT7)]
fn local_ref_in_extension_schema(#[case] root: &str, #[case] extension: &str) {
    let schema = json!({
        "$schema": root,
        "definitions": {"string": {"type": "string"}},
        "x-extra": {
            "$schema": extension,
            "definitions": {"bounded": {"$ref": "#/definitions/string", "maxLength": 1}},
            "$ref": "#/x-extra/definitions/bounded"
        },
        "$ref": "#/x-extra"
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), extension == DRAFT7);
    json_schema_check(&schema, &json!(42), false);
}

#[test]
fn local_ref_through_extension_definition() {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions": {"s": {"type": "string"}},
        "$ref": "#/x-extra",
        "x-extra": {
            "$schema": DRAFT2020,
            "$ref": "#/x-extra/definitions/entry",
            "definitions": {"entry": {
                "$ref": "#/definitions/s", "allOf": [{"$ref": "#/y-extra"}]
            }}
        },
        "y-extra": {
            "$schema": DRAFT2020,
            "$ref": "#/y-extra/definitions/bounded",
            "definitions": {"bounded": {"$ref": "#/definitions/s", "maxLength": 1}}
        }
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), false);
}

#[rstest]
#[case::legacy(DRAFT2020, DRAFT7)]
#[case::modern(DRAFT7, DRAFT2020)]
fn local_ref_from_inherited_sibling(#[case] root: &str, #[case] extension: &str) {
    // Only a modern entry follows the allOf. Otherwise y-extra is annotation
    // data and its draft must not leak into the directly referenced child.
    let mut schema = json!({
        "$schema": root,
        "definitions": {"s": {"type": "string"}},
        "type": "object",
        "properties": {
            "bounded": {"$ref": "#/y-extra/definitions/bounded"},
            "parent": {"$ref": "#/x-extra"},
            "entry": {"$ref": "#/x-extra/definitions/entry"}
        },
        "x-extra": {
            "$schema": extension,
            "definitions": {"entry": {
                "$ref": "#/definitions/s", "allOf": [{"$ref": "#/y-extra"}]
            }}
        },
        "y-extra": {
            "$schema": extension,
            "definitions": {"bounded": {"$ref": "#/definitions/s", "maxLength": 1}}
        }
    });
    for entry_first in [false, true] {
        if entry_first {
            let props = schema["properties"].as_object_mut().unwrap();
            let parent = props.remove("parent").unwrap();
            props.insert("parent".into(), parent);
        }
        json_schema_check(&schema, &json!({"bounded": "a"}), true);
        json_schema_check(&schema, &json!({"bounded": "ab"}), false);
    }
}

#[test]
fn local_ref_self_invalidating_draft() {
    let mut schema = json!({
        "$schema": DRAFT2020,
        "definitions": {"s": {"type": "string"}},
        "$ref": "#/x-extra/definitions/entry",
        "x-extra": {
            "$schema": DRAFT7,
            "definitions": {"entry": {
                "$ref": "#/definitions/s", "allOf": [{"$ref": "#/x-extra"}]
            }}
        }
    });
    // Following the only reference to the parent would disable that reference.
    json_err_test(&schema, "Could not determine the drafts");
    schema["allOf"] = json!([{"$ref": "#/x-extra"}]);
    json_schema_check(&schema, &json!("ab"), true);
}

#[cfg(feature = "referencing")]
#[test]
fn local_ref_relative_to_extension_id() {
    let mut schema = json!({
        "$schema": DRAFT2020,
        "$id": "https://example.com/root",
        "$defs": {
            "text": {"$id": "sub/value", "type": "string"},
            "number": {"$id": "value", "type": "integer"}
        },
        "x-extra": {"$id": "sub/extension", "$ref": "value"},
        "$ref": "#/x-extra"
    });
    json_schema_check(&schema, &json!("ab"), true);
    json_schema_check(&schema, &json!(42), false);
    // The registry has already entered the relative ID under $defs.
    schema["$defs"]["registered"] = schema.as_object_mut().unwrap().remove("x-extra").unwrap();
    schema["$ref"] = json!("#/$defs/registered");
    json_schema_check(&schema, &json!("ab"), true);
    json_schema_check(&schema, &json!(42), false);
}

#[test]
fn local_ref_to_extension_child_first() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {"string": {"type": "string"}},
        "x/a": {
            "$schema": DRAFT2020,
            "$defs": {"bounded": {"$ref": "#/definitions/string", "maxLength": 1}},
            "$ref": "#/x~1a/$defs/bounded"
        },
        "type": "object",
        "properties": {
            "child": {"$ref": "#/x~1a/$defs/bounded"},
            "parent": {"$ref": "#/x~1a"}
        }
    });
    json_schema_check(&schema, &json!({"child":"a", "parent":"a"}), true);
    json_schema_check(&schema, &json!({"child":"ab"}), false);
    json_schema_check(&schema, &json!({"parent":"ab"}), false);
    schema["properties"]
        .as_object_mut()
        .unwrap()
        .remove("parent");
    schema["default"] = json!({"$ref": "#/x~1a"});
    json_schema_check(&schema, &json!({"child":"ab"}), true);
}

#[cfg(feature = "referencing")]
#[test]
fn local_ref_in_explicit_resource_by_uri() {
    let schema = json!({
        "$id": "https://example.com/root",
        "$schema": DRAFT7,
        "definitions": {"string": {"type":"string"}},
        "x-extra": {
            "$schema": DRAFT2020,
            "definitions": {"a b": {"$ref":"#/definitions/string","maxLength":1}},
            "$ref": "#/x-extra/definitions/a%20b"
        },
        "allOf": [{"$ref": "https://example.com/root#/x-extra"}]
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), false);
}

#[cfg(feature = "referencing")]
#[rstest]
#[case::absolute("https://example.com/resource")]
#[case::local("")]
fn local_ref_entering_another_resource(#[case] base: &str) {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions": {"string": {"type": "integer"}, "resource": {
            "$id": "https://example.com/resource",
            "definitions": {"string": {"type": "string"}},
            "x-extra": {
                "$schema": DRAFT2020,
                "definitions": {"bounded": {"$ref": format!("{base}#/definitions/string"), "maxLength": 1}},
                "$ref": format!("{base}#/x-extra/definitions/bounded")
            }
        }},
        "allOf": [{"$ref": "https://example.com/resource#/x-extra"}]
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!("ab"), false);
    json_schema_check(&schema, &json!(42), false);
}

#[rstest]
#[case::any_of("anyOf", "#/definitions/never")]
#[case::one_of_alias("oneOf", "#/definitions/alias")]
fn ref_to_unsatisfiable_branch(#[case] key: &str, #[case] target: &str) {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions": {"never": false, "alias": {"$ref": "#/definitions/never"}},
        (key): [{"$ref": target, "type":"string"}, {"type":"integer"}]
    });
    json_schema_check(&schema, &json!(42), true);
    json_schema_check(&schema, &json!("a"), false);
}

#[test]
fn ref_unsatisfiable_during_compilation() {
    // These constraints are only checked when generating the lexer or grammar.
    for target in [
        json!({"type":"string", "minLength":2, "maxLength":1}),
        json!({"type":"string", "pattern":"^abc$", "maxLength":1}),
        json!({"type":"number", "minimum":2, "maximum":1}),
        json!({"type":"array", "minItems":2, "maxItems":1}),
        json!({"type":"object", "required":["p"], "properties":{"p":false}}),
    ] {
        let schema = json!({
            "$schema": DRAFT7,
            "definitions": {"never": target},
            "anyOf": [
                {"$ref":"#/definitions/never", "type":target["type"]},
                {"type":"boolean"}
            ]
        });
        json_schema_check(&schema, &json!(true), true);
        json_schema_check(&schema, &json!("a"), false);
    }
}

#[test]
fn ref_unsatisfiable_through_alias() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {
            "never": {"type":"string", "minLength":2, "maxLength":1},
            "alias": {"$ref":"#/definitions/never"}
        },
        "type": "object",
        "properties": {
            "bad": {"$ref":"#/definitions/alias", "type":"string"},
            "other": {"$ref":"#/definitions/never"},
            "next": {"$ref":"#"}
        }
    });
    json_schema_check(&schema, &json!({"next":{}}), true);
    json_schema_check(&schema, &json!({"next":{"bad":"x"}}), false);
    json_schema_check(&schema, &json!({"other":"xx"}), false);
    schema["required"] = json!(["bad"]);
    json_err_test(&schema, "required property 'bad' is unsatisfiable");
}

#[test]
fn ref_impossible_property_with_min_properties() {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions": {"never": {"type":"string", "minLength":2, "maxLength":1}},
        "type":"object", "minProperties":1,
        "properties":{"x":{"$ref":"#/definitions/never", "type":"string"}}
    });
    json_schema_check(&schema, &json!({"y":1}), true);
    json_schema_check(&schema, &json!({}), false);
    json_schema_check(&schema, &json!({"x":"a"}), false);
}

#[test]
fn ref_alias_after_recursive_target_is_known() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {
            "A": {"allOf":[{"$ref":"#/definitions/B"},false]},
            "B": {"$ref":"#/definitions/A"}
        },
        "type":"object", "minProperties":1,
        "properties":{
            "bad":{"$ref":"#/definitions/A", "type":"string"},
            "x":{"type":"string"}
        },
        "additionalProperties":{"$ref":"#/definitions/B", "type":"string"}
    });
    // B was compiled before A became impossible. Its later use must
    // still close the object for the minProperties check.
    json_schema_check(&schema, &json!({"x":"a"}), true);
    json_schema_check(&schema, &json!({}), false);
    json_schema_check(&schema, &json!({"y":"a"}), false);

    // The target can also be a productive recursive definition.
    schema["definitions"]["A"] = json!({"type":"object","properties":{
        "next":{"$ref":"#/definitions/B"}
    }});
    schema["minProperties"] = json!(0);
    json_schema_check(&schema, &json!({"y":{"next":{}}}), true);
    json_schema_check(&schema, &json!({"y":{"next":"a"}}), false);
}

#[test]
fn ref_alias_cycle_in_discarded_branch() {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions":{
            "A":{"$ref":"#/definitions/B"},
            "B":{"$ref":"#/definitions/A"}
        },
        "anyOf":[{"allOf":[{"$ref":"#/definitions/A"}, false]}, {"type":"boolean"}]
    });
    json_schema_check(&schema, &json!(true), true);
    json_schema_check(&schema, &json!(0), false);
}

#[test]
fn ref_to_impossible_target_inside_recursive_object() {
    let mut schema = json!({
        "$schema":DRAFT7,
        "definitions":{
            "A":{"allOf":[{"$ref":"#/definitions/B"},false]},
            "B":{
                "type":"object", "minProperties":1,
                "properties":{"x":{"type":"string"}},
                "additionalProperties":{"$ref":"#/definitions/A"}
            }
        },
        "type":"object",
        "properties":{
            "bad":{"$ref":"#/definitions/A","type":"string"},
            "good":{"$ref":"#/definitions/B","type":"object",
                    "properties":{"x":true},"additionalProperties":false}
        }
    });
    // B is built before A is known to be impossible. Its reference still
    // has to close the object, even when it is nested in another constraint.
    let closed = |schema: &Value| {
        json_schema_check(schema, &json!({"good":{"x":"a"}}), true);
        json_schema_check(schema, &json!({"good":{}}), false);
        json_schema_check(schema, &json!({"good":{"y":"a"}}), false);
    };
    closed(&schema);
    schema["definitions"]["B"]["additionalProperties"] = json!({"anyOf":[
        {"$ref":"#/definitions/A"}, {"type":"string","minLength":2,"maxLength":1}
    ]});
    closed(&schema);
    schema["definitions"]["B"]["patternProperties"] = json!({"^y":{"$ref":"#/definitions/A"}});
    closed(&schema);
    // A supported sibling must not override the target's open object.
    schema["definitions"]["B"]["additionalProperties"] = json!({"type":"string"});
    json_err_test(&schema, "min/maxProperties only supported");
}

#[test]
fn ref_impossible_aliases_do_not_duplicate_the_grammar() {
    use llguidance::{api::ParserLimits, GrammarBuilder, JsonCompileOptions};

    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions":{"never":{"type":"string", "minLength":2, "maxLength":1}},
        "type":"object", "additionalProperties":false,
        "properties":{"x":{"$ref":"#/definitions/never", "type":"string"}}
    });
    for i in 0..10 {
        schema["properties"][format!("a{i}")] = json!({"type":"string"});
    }
    let size = |schema| {
        let limits = ParserLimits {
            max_grammar_size: 220,
            ..Default::default()
        };
        JsonCompileOptions::default()
            .json_to_llg(GrammarBuilder::new(None, limits), schema)
            .unwrap()
            .builder
            .size()
    };
    let direct = size(schema.clone());
    for i in 0..12 {
        schema["definitions"][i.to_string()] = json!({"$ref":schema["properties"]["x"]["$ref"]});
        schema["properties"]["x"]["$ref"] = json!(format!("#/definitions/{i}"));
    }
    assert_eq!(size(schema), direct);
}

#[test]
fn ref_impossible_fields_under_grammar_limit() {
    use llguidance::{api::ParserLimits, GrammarBuilder, JsonCompileOptions};

    let mut schema = json!({
        "$schema":DRAFT7,
        "definitions":{
            "never":{"type":"string", "minLength":2, "maxLength":1},
            "wrapper":{"type":"object", "required":["p"], "properties":{"p":{"$ref":"#/definitions/never"}}}
        },
        "type":"object", "properties":{}, "additionalProperties":false
    });
    let compile = |schema| {
        let limits = ParserLimits {
            max_grammar_size: 220,
            ..Default::default()
        };
        JsonCompileOptions::default().json_to_llg(GrammarBuilder::new(None, limits), schema)
    };
    let empty = compile(schema.clone()).unwrap().builder.size();
    for (name, ty) in [("never", "string"), ("wrapper", "object")] {
        for i in 0..200 {
            schema["properties"][format!("field{i}")] = json!({
                "$ref":format!("#/definitions/{name}"), "type":ty
            });
        }
        assert_eq!(compile(schema.clone()).unwrap().builder.size(), empty);
        json_schema_check(&schema, &json!({}), true);
        json_schema_check(&schema, &json!({"field0":"a"}), false);
    }
    // A recursive dependency in the worklist must not keep the probe alive.
    schema["definitions"]["wrapper"]["properties"]["next"] =
        json!({"$ref":"#/definitions/wrapper"});
    assert_eq!(compile(schema.clone()).unwrap().builder.size(), empty);

    // If the properties can really be present, the limit must still apply.
    schema["definitions"]["never"] = json!({"type":"string"});
    assert!(compile(schema)
        .err()
        .unwrap()
        .to_string()
        .contains("grammar size"));
}

#[test]
fn ref_to_unsatisfiable_property() {
    let schema = json!({
        "$schema": DRAFT7,
        "definitions": {"never": {"allOf": [{"type":"number"}, {"type":"string"}]}},
        "type": "object",
        "properties": {"x": {"type": "string", "$ref": "#/definitions/never"}}
    });
    json_schema_check(&schema, &json!({}), true);
    json_schema_check(&schema, &json!({"x":"a"}), false);
}

#[test]
fn oneof_ref_completed_after_recursive_branch() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {
            "A": {
                "type":"object", "minProperties":1, "maxProperties":0,
                "properties":{"child":{"$ref":"#/definitions/B"}}
            },
            "B": {"oneOf":[{"$ref":"#/definitions/A"},{"type":"integer"}]}
        },
        "type":"object", "additionalProperties":false,
        "properties":{
            "bad":{"$ref":"#/definitions/A","type":"object"},
            "good":{"$ref":"#/definitions/B","type":"integer"}
        }
    });
    // B was normalized before A was known to be impossible.
    json_schema_check(&schema, &json!({"good":1}), true);
    json_schema_check(&schema, &json!({"good":{}}), false);
    json_schema_check(&schema, &json!({"bad":{}}), false);
    // A productive recursive object and an integer are also disjoint.
    schema["definitions"]["A"]
        .as_object_mut()
        .unwrap()
        .remove("maxProperties");
    schema["definitions"]["A"]["required"] = json!(["child"]);
    json_schema_check(&schema, &json!({"good":{"child":1}}), true);
    json_schema_check(&schema, &json!({"good":{"child":"s"}}), false);
    // The type next to the reference cannot prove exclusivity.
    schema["definitions"]["B"]["oneOf"][1] = json!({"type":"object"});
    json_err_test(&schema, "oneOf constraints are not supported");
}

#[test]
fn oneof_ref_impossible_during_grammar_generation() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions":{"never":{"type":"string","minLength":2,"maxLength":1}},
        "oneOf":[{"$ref":"#/definitions/never","type":"string"},{"type":"string"}]
    });
    json_schema_check(&schema, &json!("ab"), true);
    json_schema_check(&schema, &json!(1), false);
    schema["definitions"]["never"]["minLength"] = json!(0);
    json_err_test(&schema, "oneOf constraints are not supported");
}

#[test]
fn oneof_uses_ref_targets_in_draft7() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {
            "s": {"type": "string"},
            "n": {"type": "integer"}
        },
        "oneOf": [
            {"$ref": "#/definitions/s", "type": "string"},
            {"$ref": "#/definitions/n", "type": "integer"}
        ]
    });
    json_schema_check(&schema, &json!("a"), true);
    json_schema_check(&schema, &json!(1), true);
    json_schema_check(&schema, &json!(false), false);

    // The sibling types cannot prove disjointness when the targets overlap.
    schema["definitions"]["n"] = json!({"type": "string"});
    json_err_test(&schema, "oneOf constraints are not supported");
    schema["oneOf"][1]["$ref"] = json!("#/definitions/s");
    json_err_test(&schema, "oneOf constraints are not supported");
}

#[test]
fn oneof_ref_discriminator_in_draft7() {
    let branch = |name| {
        json!({
            "type":"object", "required":["tag"],
            "properties":{"tag":{"$ref":format!("#/definitions/{name}"), "type":"string"}}
        })
    };
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions":{"a":{"const":"a"}, "b":{"const":"b"}},
        "oneOf":[branch("a"),branch("b")]
    });
    json_schema_check(&schema, &json!({"tag":"a"}), true);
    json_schema_check(&schema, &json!({"tag":"b"}), true);
    json_schema_check(&schema, &json!({"tag":"c"}), false);
    schema["definitions"]["b"] = json!({"$ref":"#/definitions/a"});
    json_err_test(&schema, "oneOf constraints are not supported");
    schema["definitions"]["b"] = branch("b");
    schema["definitions"]["a"] = branch("a");
    json_err_test(&schema, "oneOf constraints are not supported");
}

#[test]
fn oneof_ref_cycle_before_discriminator() {
    let branch = |key| {
        json!({
            "type":"object", "required":["next","tag"],
            "properties":{
                "next":{"$ref":format!("#/definitions/{key}")},
                "tag":{"$ref":format!("#/definitions/tag{key}"), "type":"string"}
            }
        })
    };
    let schema = json!({
        "$schema":DRAFT7,
        "definitions":{
            "a":{"anyOf":[branch("a"),{"type":"null"}]},
            "b":{"anyOf":[branch("b"),{"type":"null"}]},
            "taga":{"const":"a"}, "tagb":{"const":"b"}
        },
        "oneOf":[branch("a"), branch("b")]
    });
    json_schema_check(&schema, &json!({"next":null,"tag":"a"}), true);
    json_schema_check(&schema, &json!({"next":null,"tag":"c"}), false);
}

#[test]
fn oneof_ref_reused_by_the_other_branch() {
    let a = json!({"$ref":"#/definitions/a", "type":"object"});
    let b = json!({"$ref":"#/definitions/b", "type":"object"});
    for options in [json!([a, b]), json!([b, a])] {
        let schema = json!({
            "$schema":DRAFT7,
            "definitions":{
                "a":{"type":"object", "required":["p"], "properties":{"p":{"type":"string"}}},
                "b":{"type":"object", "required":["p"], "properties":{"p":a}}
            },
            "oneOf":options
        });
        json_schema_check(&schema, &json!({"p":"x"}), true);
        json_schema_check(&schema, &json!({"p":{"p":"x"}}), true);
        json_schema_check(&schema, &json!({"p":{"p":1}}), false);
    }
}

#[test]
fn oneof_ref_width_does_not_count_as_depth() {
    let mut required: Vec<_> = (0..130).map(|i| format!("p{i}")).collect();
    let mut left = json!({});
    let mut right = json!({});
    let mut value = json!({});
    for name in &required {
        left[name] = json!({"$ref":"#/definitions/flag", "type":"boolean"});
        right[name] = json!({"type":"boolean"});
        value[name] = json!(true);
    }
    required.push("tag".into());
    left["tag"] = json!({"$ref":"#/definitions/a", "type":"string"});
    right["tag"] = json!({"$ref":"#/definitions/b", "type":"string"});
    let schema = json!({
        "$schema":DRAFT7,
        "definitions":{"flag":{"type":"boolean"}, "a":{"const":"a"}, "b":{"const":"b"}},
        "oneOf":[
            {"type":"object", "required":required, "properties":left},
            {"type":"object", "required":required, "properties":right}
        ]
    });
    value["tag"] = json!("a");
    json_schema_check(&schema, &value, true);
    value["tag"] = json!("c");
    json_schema_check(&schema, &value, false);
}

#[test]
fn oneof_ref_shared_subtrees_before_discriminator() {
    let mut defs = json!({"a":{"const":"a"}, "b":{"const":"b"}});
    let mut branches = vec![];
    for tag in ["a", "b"] {
        let mut node = json!({"type":"null"});
        // Each level shares the previous one. Re-expanding both children
        // during every comparison would use exponentially many lookups.
        for i in 0..15 {
            let name = format!("{tag}{i}");
            defs[&name] = json!({
                "type":"object", "required":["x","y"], "properties":{"x":node, "y":node}
            });
            node = json!({"$ref":format!("#/definitions/{name}")});
        }
        branches.push(json!({
            "type":"object", "required":["data","tag"],
            "properties":{
                "data":{"anyOf":[node, {"type":"null"}]},
                "tag":{"$ref":format!("#/definitions/{tag}"), "type":"string"}
            }
        }));
    }
    let schema = json!({"$schema":DRAFT7, "definitions":defs, "oneOf":branches});
    json_schema_check(&schema, &json!({"data":null,"tag":"b"}), true);
    json_schema_check(&schema, &json!({"data":null,"tag":"c"}), false);
}

#[test]
fn oneof_ref_aliases_and_recursion() {
    let mut schema = json!({
        "$schema": DRAFT7,
        "definitions": {
            "a": {"type":"object", "required":["tag"], "properties":{"tag":{"const":"a"}}},
            "b": {"type":"object", "required":["tag"], "properties":{"tag":{"const":"b"}}},
            "alias": {"$ref":"#/definitions/a"}
        },
        "oneOf": [
            {"$ref": "#/definitions/alias", "type": "object"},
            {"$ref": "#/definitions/b", "type": "object"}
        ]
    });
    json_schema_check(&schema, &json!({"tag":"a"}), true);
    json_schema_check(&schema, &json!({"tag":"b"}), true);
    json_schema_check(&schema, &json!({"tag":"c"}), false);
    schema["definitions"]["a"] = json!({"$ref": "#/definitions/alias"});
    json_err_test(&schema, "oneOf constraints are not supported");
}

#[test]
fn ref_ignores_unsupported_sibling_in_draft7() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "definitions": {"flag": {"type":"boolean"}},
        "$ref": "#/definitions/flag",
        "not": true
    });
    json_schema_check(&schema, &json!(true), true);
    json_schema_check(&schema, &json!(42), false);
}

lazy_static! {
    static ref SIMPLE_ANYOF: Value = json!({"anyOf": [
        {"type": "integer"},
        {"type": "boolean"}
    ]});
}

#[rstest]
fn simple_anyof(#[values(json!(42), json!(true))] sample: Value) {
    json_schema_check(&SIMPLE_ANYOF, &sample, true);
}

#[rstest]
fn simple_anyof_failures(#[values(json!("string"), json!(1.2), json!([1, 2]))] sample: Value) {
    json_schema_check(&SIMPLE_ANYOF, &sample, false);
}

#[rstest]
#[case(&json!(true), true)]
#[case(&json!(42), true)]
#[case(&json!("string"), false)]
#[case(&json!([1, 2]), false)]
fn type_as_list(#[case] sample: &Value, #[case] expected_pass: bool) {
    // Turns out that "type" can be a list, which acts like anyOf
    let schema = json!({"type": ["boolean", "integer"]});
    json_schema_check(&schema, sample, expected_pass);
}

lazy_static! {
    static ref SIMPLE_ALLOF: Value = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [
            {"properties": {"foo": {"type": "string"}}, "required": ["foo"]},
            {"properties": {"bar": {"type": "integer"}}, "required": ["bar"]},
        ],
    });
}

#[rstest]
fn simple_allof(#[values(json!({"foo": "hello", "bar": 42}))] sample: Value) {
    json_schema_check(&SIMPLE_ALLOF, &sample, true);
}

#[rstest]
fn simple_allof_failures(
    #[values(json!({"foo": "hello"}), json!({"bar": 42}), json!({"foo": "hello", "bar": "not a number"}) )]
    sample: Value,
) {
    json_schema_check(&SIMPLE_ALLOF, &sample, false);
}

lazy_static! {
    static ref ALLOF_WITH_BASE: Value = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "properties": {"bar": {"type": "integer"}},
            "required": ["bar"],
            "allOf": [
                {"properties": {"foo": {"type": "string"}}, "required": ["foo"]},
                {"properties": {"baz": {"type": "null"}}, "required": ["baz"]},
            ],
    });
}

#[rstest]
#[case(&json!({"bar": 2, "foo": "quux", "baz": null}), true)]
#[case(&json!({"foo": "quux", "baz": null}), false)]
#[case(&json!({"bar": 2, "baz": null}), false)]
#[case(&json!({"bar": 2, "foo": "quux"}), false)]
#[case(&json!({"bar": 2}), false)]
fn allof_with_base(#[case] sample: &Value, #[case] expected_pass: bool) {
    json_schema_check(&ALLOF_WITH_BASE, sample, expected_pass);
}

#[rstest]
#[case(-35, false)]
#[case(0, false)]
#[case(29, false)]
#[case(35, true)]
#[case(381925, true)]
fn allof_simple_minimum(
    #[values(NumericBounds::Inclusive, NumericBounds::Exclusive)] bound_type_1: NumericBounds,
    #[values(NumericBounds::Inclusive, NumericBounds::Exclusive)] bound_type_2: NumericBounds,
    #[case] value: i32,
    #[case] expected_pass: bool,
) {
    let b1_str = match bound_type_1 {
        NumericBounds::Inclusive => "minimum",
        NumericBounds::Exclusive => "exclusiveMinimum",
    };
    let b2_str = match bound_type_2 {
        NumericBounds::Inclusive => "minimum",
        NumericBounds::Exclusive => "exclusiveMinimum",
    };

    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [{b1_str: 30}, {b2_str: 20}],
    });
    json_schema_check(&schema, &json!(value), expected_pass);
}

#[rstest]
fn allof_additionalproperties(#[values(false, true)] additional_properties: bool) {
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
            "properties": {"bar": {"type": "integer"}},
            "additionalProperties": additional_properties,
    });

    let minimal_obj = json!({"bar": 2});
    json_schema_check(&schema, &minimal_obj, true);

    let extra_obj = json!({"bar": 2, "foo": "quux"});
    #[allow(clippy::bool_comparison)]
    json_schema_check(&schema, &extra_obj, additional_properties == true);
}

#[rstest]
#[case(3, false)]
#[case(5, false)]
#[case(9, false)]
#[case(15, true)]
#[case(20, false)]
#[case(45, true)]
fn allof_multipleof(#[case] value: i32, #[case] expected_pass: bool) {
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [{"multipleOf": 3}, {"multipleOf": 5}],
    });
    json_schema_check(&schema, &json!(value), expected_pass);
}

#[rstest]
#[case("a", true)]
#[case("b", true)]
// Issue 224 #[case("bb", false)]
// Issue 224 #[case("aa", false)]
#[case("", false)]
#[case(" ", false)]
fn allof_string_patterns(#[case] value: &str, #[case] expected_pass: bool) {
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [
            {"type": "string", "pattern": r"\w+"},
            {"type": "string", "pattern": r"\w?"}
        ]
    });
    json_schema_check(&schema, &json!(value), expected_pass);
}

#[rstest]
fn allof_unsatisfiable_false_schema(#[values(true, false)] other_schema: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [other_schema, false],
    });
    json_err_test(schema, "Unsatisfiable schema: schema is false");
}

#[rstest]
fn allof_unsatisfiable() {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [
            {"type": "integer", "minimum": 10},
            {"type": "integer", "maximum": 5}
        ]
    });
    json_err_test(
        schema,
        "Unsatisfiable schema: minimum (10) is greater than maximum (5)",
    );
}

#[rstest]
#[case(&json!("a"), false)]
#[case(&json!("ab"), true)]
#[case(&json!(1), false)]
#[case(&json!(2), true)]
fn anyof_allof_nested(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "anyOf": [
            {"allOf": [
                {"type": "string"},
                {"minLength": 2}
            ]},
           {"allOf": [
                {"type": "integer"},
                {"minimum": 2}
            ]}
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!("a"), false)]
#[case(&json!("ab"), true)]
#[case(&json!(1), false)]
#[case(&json!(2), true)]
fn allof_anyof_nested(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [
            {"anyOf": [
                {"type": "string"},
                {"minimum": 2}
            ]},
           {"anyOf": [
                {"type": "integer"},
                {"minLength": 2}
            ]}
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!("a"), true)]
#[case(&json!("b"), true)]
#[case(&json!(1), false)]
fn anyof_one_unsatisfiable(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "anyOf": [
            {"allOf": [
                {"type": "integer", "minimum": 10},
                {"type": "integer", "maximum": 5}
            ]},
            {"type": "string"}
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!("a"), true)]
#[case(&json!("b"), true)]
#[case(&json!(1), true)]
#[case(&json!(2.0), false)]
fn oneof_smoke(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "oneOf": [
            {"type": "string"},
            {"type": "integer"}
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!("a"), true)]
#[case(&json!("b"), true)]
#[case(&json!(1), false)]
#[case(&json!(3), true)]
fn oneof_anyof_1(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "oneOf": [
            {"type": "string"},
            {"anyOf": [{"enum": [3, 6, 15, 30]}]}
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!("a"), true)]
#[case(&json!("b"), true)]
#[case(&json!(1), false)]
#[case(&json!(3), true)]
fn oneof_anyof_2(#[case] value: &Value, #[case] expected_pass: bool) {
    // Reverses the order of the schema
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "oneOf": [
            {"anyOf": [{"enum": [3, 6, 15, 30]}]},
            {"type": "string"},
        ]
    });
    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!({"a": "hello"}), true)]
#[case(&json!({"a": "hello", "b": 42}), true)]
#[case(&json!({"a": "hello", "c": 817.2}), true)]
#[case(&json!({"a": "hello", "b": 42, "c": 41.3}), false)]
fn anyof_object_schema(#[case] value: &Value, #[case] expected_pass: bool) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "anyOf": [
            {
                "type": "object",
                 "properties": {"a": {"type": "string"}, "b": {"type":"integer"}},
                  "required": ["a"],
                   "additionalProperties": false
            },
            {
                "type": "object",
                 "properties": {"a": {"type": "string"}, "c": {"type":"number"}},
                  "required": ["a"],
                   "additionalProperties": false
            }
        ],
    });

    json_schema_check(schema, value, expected_pass);
}

#[rstest]
#[case(&json!({"a": "hello"}), true)]
#[case(&json!({"a": "hello", "b": 42}), true)]
#[case(&json!({"a": "hello", "b": 42, "another":{}}), true)]
#[case(&json!({"a": "hello", "c": 817.2}), true)]
#[case(&json!({"a": "hello", "b": 42, "c": 41.3}), false)]
#[case(&json!({"a": "hello", "b": 42, "c": 41.3, "another": []}), false)]
fn anyof_object_schema_with_additional_properties(
    #[case] value: &Value,
    #[case] expected_pass: bool,
) {
    let schema = &json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "anyOf": [
            {
                "type": "object",
                 "properties":
                  {"a": {"type": "string"},
                   "b": {"type":"integer"}},
                    "required": ["a"],
                    "additionalProperties": {"type": "object"}
                },
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                     "c": {"type":"number"}},
                      "required": ["a"],
                       "additionalProperties": {"type": "array"}
                    }
        ],
    });

    json_schema_check(schema, value, expected_pass);
}

#[rstest]
fn allof_anyof_oneof_combined() {
    let schema = &json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "allOf": [{"enum": [2, 6, 10, 30]}],
            "anyOf": [{"enum": [3, 6, 15, 30]}],
            "oneOf": [{"enum": [5, 10, 15, 30]}],
    });

    for i in -35..=35 {
        let value = json!(i);
        let expected_pass = i == 30;
        json_schema_check(schema, &value, expected_pass);
    }
}

#[rstest]
#[case::root(json!({"$schema": "http://example.com/custom-meta", "type": "integer"}))]
#[case::subschema(json!({"allOf": [{"$schema": "http://example.com/custom-meta", "type": "integer"}]}))]
fn unknown_meta_schema_is_rejected(#[case] schema: Value) {
    json_err_test(
        &schema,
        "Unknown specification: http://example.com/custom-meta",
    );
}
