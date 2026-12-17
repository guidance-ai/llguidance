fn main() {
    let include = std::path::PathBuf::from(
        std::env::var_os("DEP_LLGUIDANCE_INCLUDE")
            .expect("llguidance_c_impl sets DEP_LLGUIDANCE_INCLUDE"),
    );

    cc::Build::new()
        .file("consumer.c")
        .include(&include)
        .std("c11")
        .compile("llguidance_c_consumer");
    println!("cargo::rerun-if-changed=consumer.c");
    println!(
        "cargo::rerun-if-changed={}",
        include.join("llguidance.h").display()
    );
}
