#!/bin/sh

# installing guidance for deps
# Keep mypy at 2.4.1 until the no-any-return error in _tokenizer.py is resolved.
pip install pytest guidance huggingface_hub tokenizers jsonschema maturin[zig] \
    torch transformers==4.52.1 bitsandbytes ipython psutil mypy==2.4.1 llama_cpp_python \
    tiktoken
pip uninstall -y guidance

# print out versions
rustc --version
python --version
