fn main() {
    // Dependent build scripts receive this directory as DEP_LLGUIDANCE_INCLUDE.
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR");
    println!("cargo::metadata=include={crate_dir}");
    println!("cargo::rerun-if-changed=build.rs");
}
