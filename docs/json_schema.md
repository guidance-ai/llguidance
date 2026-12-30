# JSON schema -> llguidance converter

This sub-module converts JSON schema to llguidance grammar.

It aims to either produce a grammar conformant to the JSON schema semantics (Draft 2020-12), or give an error,
but [see below](#departures-from-json-schema-semantics) for some known differences.

There are various limits on the size of the input schema and the resulting grammar.
However, we've successfully processed schemas up to 4 MB in size.

For features that are not fully supported, we provide percentages of support among
the 11k [maskbench](https://github.com/guidance-ai/jsonschemabench/tree/main/maskbench) schemas.

## Inspecting normalization and lowering

`LLMatcher.inspect_json_schema` provides a diagnostic view of the actual
normalization and JSON-lowering path. It returns a JSON-encoded versioned
envelope rather than the input wrapper returned by `grammar_from_json_schema`:

```python
import json
from llguidance import LLMatcher

diagnostic = json.loads(LLMatcher.inspect_json_schema({
    "allOf": [
        {"type": "number", "minimum": 3},
        {"maximum": 8},
    ]
}))
print(diagnostic["normalized"]["root"])
print(diagnostic["normalized"]["definitions"])
print(diagnostic["grammar"])
print(diagnostic["lexer"])
```

Version 1 includes the normalized root, a sorted map of reference definitions,
effective compiler options, warning messages with occurrence counts, and paired
grammar and lexer text from the same lowering. Definitions retain reference
nodes instead of expanding cycles. Object property order is preserved.

The stage is **before tokenization and grammar optimization**. The diagnostic
does not include tokenizer-specific masks or certify the behavior of an
external structured-output service. Debug strings are unstable, are not
round-trip JSON Schema, and are not promised to be executable Lark. Existing
lexer renderers limit expressions to 512 characters; the envelope explicitly
marks that debug text may be truncated. Use both the grammar and lexer fields,
since terminals carry constraints that rule names alone do not explain.

Python option precedence is unchanged: defaults, embedded `x-guidance`, then
explicit overrides. The input objects are not modified. The underlying Rust
method follows `json_to_llg_with_overrides`, where an embedded option object
replaces the supplied Rust defaults. Normalization or lowering errors raise
`ValueError` in Python without returning a partial diagnostic. An unsatisfiable
schema is therefore still an error, and lenient warnings remain visible.

The optional `limits` argument uses `LLParserLimits` for lowering. Existing
schema normalization depth/size limits still apply. This diagnostic is a
debugging aid, not a stable traversable internal representation.

## Supported JSON schema features

Following JSON schema features are supported.

Core features:

- `anyOf`
- `oneOf` (68%) - converted to `anyOf` only when provably equivalent
- `allOf` (98%) - intersection of certain schemas is not supported right now
- `$ref` - external/remote refs unsupported
- `const`
- `enum`
- `type` - both single type and array of types
- sibling keys - when schema has keywords in addition to `anyOf`, `allOf`, `$ref`, the result is intersection

Array features:

- `items`
- `prefixItems`
- `minItems`
- `maxItems`

Object features:

- `properties` - order of properties is fixed to the order in schema
- `additionalProperties`
- `patternProperties` (98%) - they have to be disjoint
- `required`
- `minProperties` and `maxProperties` (90%) - only supported when everything defined in `properties`
  is `required` (i.e., it only limits `additionalProperties` or `patternProperties`) - this covers
  case of an object used as a map with upper/lower bounds on the number of keys;
  there is also some special handling for either/both being `0` or `1` -
  mostly for the case of at-least-one-property-required

String features:

- `minLength`
- `maxLength`
- `pattern` (99%) - lookarounds not supported
- `format` (74%), with the following formats: `date-time`, `time`, `date`, `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `uuid`, `uri`

Number features (for both integer and number):

- `minimum`
- `maximum`
- `exclusiveMinimum`
- `exclusiveMaximum`
- `multipleOf`

Integer bounds are normalized through binary64 (`f64`) and then converted to
signed 64-bit integers (`i64`). At magnitudes of `2^53` or greater, exact bounds
and one-unit adjustments for exclusive bounds are not guaranteed. For example,
`minimum` of `9007199254740993` rounds to `9007199254740992`, and
`exclusiveMinimum` of `9007199254740992` loses its one-unit adjustment.
Bounds outside the signed 64-bit range are clamped during conversion to `i64`.
The full inclusive range from `-9223372036854775808` to `9223372036854775807`
is supported. Omitting a bound leaves the generated integers unbounded in
that direction.

## Departures from JSON schema semantics

- order of object properties is fixed, see below
- string `format` is enforced by default, with unrecognized or unimplemented formats returning errors
- for properties specified with `additionalProperties` or `patternProperties`, the grammar does not enforce unique keys;
  the ones listed in `properties` are enforced uniquely, in given order

## Whitespace handling

By default any whitespace is allowed inside of the JSON object.
Whitespace is not allowed before the first `{` or after the last `}`.
You can modify your grammar easily to allow initial or trailing whitespace.

You can set top-level `"x-guidance"` key to control this.
Following keys are available inside of it:

- `item_separator`, defaults to `","` - a regex pattern for the separator between array items or object properties
- `key_separator`, defaults to `":"` - a regex pattern for the separator between object keys and values
- `whitespace_flexible`, defaults to `true`; set to `false` to enforce compact JSON representation
- `whitespace_pattern`, optional string, overrides `whitespace_flexible`. The regex
  is matched at most once at each location where JSON whitespace is allowed, so upper
  bounds such as `r"[\x20\x0A\x0D\x09]{1,8}"` are enforced.
  `whitespace_flexible: true` is equivalent to
  `whitespace_pattern: r"[\x20\x0A\x0D\x09]+"`.
- `coerce_one_of`, defaults to `false`; when set to `true`, the `"oneOf"` will be treated as `"anyOf"`
- `json_allowed_escapes`, optional string, defaults to `"nrbtf\\\"u"`; controls which escape
  sequences are allowed after `\` in JSON strings. Each character in the string enables the
  corresponding escape (for example, `n` enables `\n`, `u` enables `\uXXXX`). Set to
  `"nrbtf\\\""` to disallow `\uXXXX` escapes. Note that removing `u` means control characters
  without named escapes (for example, U+0000, U+001E) become unrepresentable.
- `json_allow_general_unicode_escapes`, defaults to `false`; when enabled, strings and object keys without
  regex constraints can also use `\uXXXX` for printable characters. Valid surrogate pairs count
  as one character for `minLength` and `maxLength`, and unpaired surrogates are rejected.
  Unicode escapes remain disabled when `json_allowed_escapes` does not include `u`.
- `lenient`, defaults to `false`; when set to `true`, the unsupported keywords and formats will be ignored; implies `coerce_one_of: true`

For example:

```json
{
   "x-guidance": {
      "whitespace_flexible": false
   },
   "type": "object",
   "properties": {
      "a": {
         "type": "string"
      }
   }
}
```

The separators are treated as regex patterns, allowing for flexible formatting:

```json
{
   "x-guidance": {
      "item_separator": "\\s{0,2},\\s{0,2}",
      "key_separator": "\\s{0,2}:\\s{0,2}",
      "whitespace_flexible": false
   },
   "type": "object",
   "properties": {
      "a": { "type": "number" },
      "b": { "type": "number" }
   }
}
```

This will match JSON like `{"a":1,"b":2}`, `{"a": 1, "b": 2}`, or `{"a"  :  1 , "b":2}`,
but not `{"a":1,   "b":2}` (too much whitespace after comma).

The `"x-guidance"` key is only recognized at the top level of the schema.


## Property order

### TL;DR

Properties follow order in `properties` map.
When schemas are merged with `allOf` etc., the `properties` maps are merged in order.
Any `additionalProperties` or `patternProperties` come in any order, but after `properties` and `required`.

Easiest way to override this, is to include `"my_property": true` in appropriate position in `"properties"`,
before `anyOf/allOf/oneOf/$ref`.

### Details, best ignored

While this algorithm may not be the easiest to implement, we judge it to be the least surprising to the user.
Basically, the schema is processed line-by-line, left-to-right, and property order is fixed as we go.

The enforced property order during generation is as follows:
1. Each property in the `"properties"` object, in order of appearance
2. Each property in `"required"`, in order of appearance (if not already in `"properties"` they are constrained with `"additionalProperties"`)

When two schemas are joined (more than two is defined inductively), the resulting `"properties"` object will have order given by:
1. Each property in the left schema, in order of appearance
2. Each property in the right schema, in order of appearance (if not already in the left schema)
3. Recursive cases: 
   - If the left schema defines a property that is also found in the right schema, the schema of the resulting merged property will be the result of merging the two properties with the same left,right precedence
   - If the left schema defines a property NOT found in the right schema, it will be merged on the right by the right schema's `additionalProperties`
   - If the right schema defines a property NOT found in the left schema, it will be merged on the left by the left schema's `additionalProperties`

When two schemas are joined, the resulting `"required"` array will have order given by:
1. Each property in the left `"required"`, in order of appearance
2. Each property in the right `"required"`, in order of appearance (if not in the left array)

**Note**: precedence in `"properties"` and `"required"` are tracked *separately* as schemas are merged, with the order imposed by the final schema prioritizing `"properties"` over `"required"`.

When a schema is built from multiple [applicators](https://json-schema.org/draft/2020-12/vocab/applicator), the applicators are processed *in order of appearance*.

E.g., if a schema contains both `"properties"` and `"allOf"` (which has another `"properties"` definition nested inside), the resulting constraints will depend on which of these keys appears first. The one that appears first will have precedence.

These semantics extend even to applicators that violate the typical [keyword independence](https://json-schema.org/draft/2020-12/json-schema-core#section-10.1) semantics of JSON keywords.

E.g., even though the behavior of `additionalProperties` is defined in terms of `"properties"` and `"patternProperties"` its position in a schema determines its precedence independently of the location of `"properties"`. If it applies to a property defined in a subschema of `"allOf"` or `"anyOf"`, whether it applies before or after said definition is determined by its position relative to the `"allOf"` or `"anyOf"` keyword.
