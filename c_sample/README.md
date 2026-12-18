# llguidance C++ sample

This is a simple example of how to use the llguidance library in C++.

It reads a Guidance grammar from a JSON file as well as the text that we
pretend the LLM has generated and then makes sure the text conforms to the
grammar.

## Building

Install [Rust 1.87 or later](https://www.rust-lang.org/tools/install) and a
C++20 compiler, clone the repository, and run:

```bash
make -C c_sample
```

The sample prints `OK!` for both tokenizer API versions.

Build artifacts use `target/release` by default. Set `CARGO_TARGET_DIR` to use
another location:

```bash
CARGO_TARGET_DIR=/tmp/llguidance-target make -C c_sample
```

## Making it real

For a real integration:

- replace `bogus_tokenize()` with a real tokenizer for your LLM
- make sure you pass the list of tokens to `create_tokenizer()`
- for an incoming request, create a constraint based on data in the
  request; make sure to handle errors returned by `llg_get_error()`
- while computing logits, run `llg_compute_mask()`
- sample with the returned mask
- pass the sampled token to `llg_commit_token()`

## TODO

- [ ] extend to read JSON schema
- [ ] extend to allow simple regex as constraint
