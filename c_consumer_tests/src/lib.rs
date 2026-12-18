// Links the `llg_*` functions that consumer.c calls.
extern crate llguidance_c_impl;

#[cfg(test)]
mod tests {
    extern "C" {
        fn consumer_uses_llguidance_header() -> std::ffi::c_int;
    }

    #[test]
    fn c_code_calls_llguidance_through_header() {
        // SAFETY: the C function takes no arguments and only initializes a local struct.
        let tokenizer_is_null = unsafe { consumer_uses_llguidance_header() };

        assert_eq!(tokenizer_is_null, 1);
    }
}
