"""Run from the project root: python tests/test_fixes.py"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import gpt
from generate import causal_mask
from tokenizer import Tokenizer


def test_gradients(ln_position):
    """Compare backprop against central differences (needs float64)."""
    gpt.DTYPE = np.float64
    np.random.seed(0)
    model = gpt.GPT(30, 2, 16, 4, ln_position)
    x, y = np.random.randint(0, 30, (2, 2, 6))
    mask = causal_mask(6)

    def loss():
        return model.loss_function.forward(model.forward(x, mask_attention=mask), y)

    loss()
    model.backward()
    grads = [g.copy() for _, g in model.parameters()]
    for (param, _), grad in zip(model.parameters(), grads):
        i = np.unravel_index(np.argmax(np.abs(grad)), grad.shape)
        old = param[i]
        param[i] = old + 1e-5
        up = loss()
        param[i] = old - 1e-5
        down = loss()
        param[i] = old
        numeric = (up - down) / 2e-5
        error = abs(numeric - grad[i]) / max(1e-6, abs(numeric) + abs(grad[i]))
        assert error < 1e-3, (ln_position, param.shape, error)


def test_repeated_pairs():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "repeat.txt"
        path.write_text("abababab\n")
        tok = Tokenizer.train(str(path), 270, ["<|endoftext|>"])
        assert tok.decode(tok.encode("abababab\n")) == "abababab\n"


if __name__ == "__main__":
    test_gradients("pre")
    test_gradients("post")
    test_repeated_pairs()
    print("All tests passed.")
