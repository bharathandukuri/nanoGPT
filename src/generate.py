"""Autoregressive text generation from trained GPT checkpoints."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

from gpt import GPT
from paths import (
    CHECKPOINTS_DIR,
    ROOT_DIR,
    choose_from_list,
    ensure_project_dirs,
    list_runs,
    prompt_float,
    prompt_int,
    prompt_str,
    rel_path,
)
from tokenizer import Tokenizer


def causal_mask(T: int) -> np.ndarray:
    """Create a (1, 1, T, T) upper-triangular -inf causal attention mask."""
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)
    return mask[np.newaxis, np.newaxis, :, :]


def generate_text(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    context_length: int = 64,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> str:
    """Generate tokens autoregressively using temperature and optional top-k sampling."""
    end_id = tokenizer.i_vocab.get(b"<|endoftext|>")
    tokens = tokenizer.encode(prompt) if prompt else []
    if not tokens:
        tokens = [end_id if end_id is not None else 0]

    for _ in range(max_new_tokens):
        ctx = tokens[-context_length:]
        inp = np.array([ctx], dtype=np.int64)
        mask = causal_mask(inp.shape[1])

        logits = model.forward(inp, mask_attention=mask)[0, -1, :].astype(np.float64)

        if temperature <= 0:
            next_id = int(np.argmax(logits))
        else:
            logits = logits / temperature
            if top_k is not None and 0 < top_k < len(logits):
                cutoff = np.partition(logits, -top_k)[-top_k]
                logits = np.where(logits < cutoff, -np.inf, logits)

            logits = logits - np.max(logits)
            probs = np.exp(logits)
            probs = probs / np.sum(probs)
            next_id = int(np.random.choice(len(probs), p=probs))

        tokens.append(next_id)
        if end_id is not None and next_id == end_id:
            break

    return tokenizer.decode(tokens)


def _resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_file() or path.is_dir():
        return path
    return ROOT_DIR / path_str


def load_model_from_run(
    run_dir: Path, checkpoint_name: str = "best.npz"
) -> tuple[GPT, Tokenizer, dict]:
    """Load GPT weights, tokenizer, and run_config.json from a checkpoint directory."""
    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run_config.json in {run_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ckpt_path = run_dir / checkpoint_name
    if not ckpt_path.is_file():
        fallback = "latest.npz" if checkpoint_name == "best.npz" else "best.npz"
        ckpt_path = run_dir / fallback
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"No checkpoint (.npz) found in {run_dir}")

    vocab_path = _resolve_project_path(cfg["vocab_path"])
    merges_path = _resolve_project_path(cfg["merges_path"])
    tokenizer = Tokenizer.from_files(
        vocab_path=str(vocab_path),
        merges_path=str(merges_path),
        special_tokens=["<|endoftext|>"],
    )

    model = GPT(
        vocab_size=cfg["vocab_size"],
        blocks=cfg["blocks"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        ln_position="pre",
    )

    data = np.load(ckpt_path)
    for i, (param, _) in enumerate(model.parameters()):
        param[:] = data[f"w_{i}"]

    print(
        f"Loaded {rel_path(ckpt_path)} "
        f"(step {int(data['step'])}, best_val={float(data['best_val_loss']):.4f})"
    )
    return model, tokenizer, cfg


def _interactive_prompt_loop(
    model: GPT,
    tokenizer: Tokenizer,
    context_length: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> None:
    print("\nEnter a prompt (type 'exit' or '0' to go back):")
    while True:
        prompt = input("\nPrompt> ")
        if prompt.strip().lower() in ("exit", "quit", "0"):
            break
        output = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            context_length=context_length,
            temperature=temperature,
            top_k=top_k if top_k > 0 else None,
        )
        print("\n" + "-" * 46)
        print(output)
        print("-" * 46)


def run_interactive() -> None:
    """Interactive menu to pick a trained run and generate text."""
    ensure_project_dirs()
    print("\n" + "=" * 46)
    print("               GENERATE TEXT")
    print("=" * 46)

    run_dir = choose_from_list(
        "Select a training run (models/checkpoints):",
        list_runs(),
        custom_label="Checkpoint run directory path",
    )
    if run_dir is None:
        return

    ckpt_choice = prompt_str("Checkpoint file (best.npz / latest.npz)", default="best.npz")
    try:
        model, tokenizer, cfg = load_model_from_run(run_dir, ckpt_choice)
    except (FileNotFoundError, OSError, KeyError) as error:
        print(f"Failed to load run: {error}")
        return

    max_tokens = prompt_int("Max new tokens", default=80, min_value=1)
    temperature = prompt_float("Temperature (0 = greedy)", default=0.8, min_value=0.0)
    top_k = prompt_int("Top-k (0 = disabled)", default=40, min_value=0)

    _interactive_prompt_loop(
        model, tokenizer, cfg["context_length"], max_tokens, temperature, top_k
    )


def main() -> None:
    ensure_project_dirs()
    if len(sys.argv) == 1:
        run_interactive()
        return

    parser = argparse.ArgumentParser(description="Generate text from a trained GPT run.")
    parser.add_argument(
        "--run",
        required=True,
        help="Run name under models/checkpoints or directory path",
    )
    parser.add_argument(
        "--checkpoint",
        default="best.npz",
        help="Checkpoint filename inside run dir (default: best.npz)",
    )
    parser.add_argument("--prompt", default=None, help="Prompt text (omit for interactive loop)")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.is_dir():
        run_dir = CHECKPOINTS_DIR / args.run

    model, tokenizer, cfg = load_model_from_run(run_dir, args.checkpoint)
    top_k = args.top_k if args.top_k > 0 else None

    if args.prompt is not None:
        print(
            generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=args.prompt,
                max_new_tokens=args.max_tokens,
                context_length=cfg["context_length"],
                temperature=args.temperature,
                top_k=top_k,
            )
        )
    else:
        _interactive_prompt_loop(
            model,
            tokenizer,
            cfg["context_length"],
            args.max_tokens,
            args.temperature,
            args.top_k,
        )


if __name__ == "__main__":
    main()
