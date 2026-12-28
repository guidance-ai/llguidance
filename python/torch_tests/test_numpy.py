import numpy as np
import pytest
from llguidance.numpy import apply_token_bitmask_inplace


@pytest.mark.parametrize("vocab", [31, 32, 33, 63, 64, 65])
def test_strided_token_bitmask(vocab: int) -> None:
    # Exercise the sign bit, the byte order within a word, and the next word.
    words = np.array([[-2147483647, 0, 258, 0], [256, 0, -1, 0]], dtype=np.int32)
    mask = words[:, ::2]
    logits = np.arange(2 * vocab, dtype=np.float32).reshape(2, vocab)
    expected = np.full_like(logits, -np.inf)
    for row, allowed in enumerate(([0, 31, 33, 40], [8, *range(32, 64)])):
        for token in allowed:
            if token < vocab:
                expected[row, token] = logits[row, token]

    apply_token_bitmask_inplace(logits, mask)

    np.testing.assert_array_equal(logits, expected)
