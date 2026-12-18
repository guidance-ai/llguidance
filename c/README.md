# llguidance C API

`llguidance.h` in this directory declares the C API. Two packages provide it:

- `llguidance_c`, in `artifact/`, builds the C library `libllguidance` for C
  and C++ programs.
- `llguidance_c_impl`, in this directory, is a Rust library for Rust crates
  that call the C API from C or C++ code, or that include it in a C library
  they build.

## Using from C or C++

From the repository root, build the static and shared libraries into
`target/release`:

```bash
cargo build --release -p llguidance_c
```

Then add `c/` to your include path, include `llguidance.h`, and link
`libllguidance`. The [C++ sample](../c_sample/README.md) shows a complete build.

## Using from a Rust crate

Depend on `llguidance_c_impl`. Its build script passes the directory containing
`llguidance.h` to your build script as `DEP_LLGUIDANCE_INCLUDE`:

```toml
[dependencies]
llguidance_c_impl = { git = "https://github.com/guidance-ai/llguidance", rev = "<rev>" }

[build-dependencies]
cc = "1"
```

```rust
// build.rs
use std::path::PathBuf;

fn main() {
    let include = PathBuf::from(std::env::var_os("DEP_LLGUIDANCE_INCLUDE").unwrap());
    cc::Build::new()
        .file("src/wrapper.c")
        .include(&include)
        .compile("wrapper");
    println!("cargo::rerun-if-changed=src/wrapper.c");
    println!("cargo::rerun-if-changed={}", include.join("llguidance.h").display());
}
```

- List `llguidance_c_impl` under `[dependencies]`. Cargo does not pass
  `DEP_LLGUIDANCE_INCLUDE` to crates that list it only under
  `[build-dependencies]`.
- `llguidance_c_impl` links the `llg_*` functions into your crate, including
  any static or shared library it builds. If no Rust code in your crate uses
  `llguidance_c_impl`, add `extern crate llguidance_c_impl;` so that the linker
  keeps them.
- A build can contain only one version of `llguidance_c_impl`, because each
  copy would define the same `llg_*` symbols.
