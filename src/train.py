"""Scalable GPT training loop with memmap datasets, grad accumulation, and resume."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from generate import causal_mask, generate_text
from gpt import GPT, AdamW
from paths import (
    CHECKPOINTS_DIR,
    LOGS_DIR,
    ROOT_DIR,
    choose_from_list,
    ensure_project_dirs,
    list_processed_datasets,
    list_runs,
    list_tokenizers,
    prompt_float,
    prompt_int,
    prompt_str,
    rel_path,
    resolve_data_dir,
    resolve_tokenizer_dir,
)
from tokenizer import Tokenizer


def load_dataset(data_dir: Path):
    """Open memmapped train.bin and val.bin along with meta.json."""
    with open(data_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    return train_data, val_data, meta


def get_batch(data, batch_size: int, context_length: int):
    """Sample a random batch of (B, T) inputs and next-token targets."""
    max_start = len(data) - context_length - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset length ({len(data)}) must exceed context_length + 1 ({context_length + 1})"
        )
    ix = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data[i : i + context_length] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + context_length + 1] for i in ix]).astype(np.int64)
    return x, y


def save_checkpoint(
    path: Path, model: GPT, optimizer: AdamW, step: int, tokens_seen: int, best_val_loss: float
) -> None:
    """Save model weights, AdamW moments, and training progress to an .npz file."""
    params = model.parameters()
    opt_state = optimizer.state_dict(params)

    payload = {
        "step": np.int64(step),
        "tokens_seen": np.int64(tokens_seen),
        "best_val_loss": np.float64(best_val_loss),
        "opt_t": np.int64(opt_state["t"]),
    }
    for i, (param, _) in enumerate(params):
        payload[f"w_{i}"] = param
        payload[f"m_{i}"] = opt_state["m"][i]
        payload[f"v_{i}"] = opt_state["v"][i]

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def load_checkpoint(path: Path, model: GPT, optimizer: AdamW) -> tuple[int, int, float]:
    """Restore model weights, AdamW moments, and training counters from an .npz file."""
    data = np.load(path)
    params = model.parameters()

    m_list, v_list = [], []
    for i, (param, _) in enumerate(params):
        param[:] = data[f"w_{i}"]
        m_list.append(data[f"m_{i}"])
        v_list.append(data[f"v_{i}"])

    optimizer.load_state_dict(
        {"t": data["opt_t"], "m": m_list, "v": v_list},
        params,
    )
    return int(data["step"]), int(data["tokens_seen"]), float(data["best_val_loss"])


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay learning rate schedule."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def clip_grad_norm(grads: list[np.ndarray], max_norm: float = 1.0) -> float:
    """Scale gradients in-place if their global L2 norm exceeds max_norm."""
    total_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g *= scale
    return total_norm


def estimate_loss(
    model: GPT,
    data,
    batch_size: int,
    context_length: int,
    mask: np.ndarray,
    eval_iters: int = 10,
) -> float:
    """Average cross-entropy loss across eval_iters random batches."""
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, batch_size, context_length)
        logits = model.forward(x, mask_attention=mask)
        losses.append(float(model.loss_function.forward(logits, y)))
    return sum(losses) / len(losses)


def _load_resume_config(args) -> None:
    """Populate missing model/data args from run_config.json when resuming."""
    if not args.resume:
        return
    resume_path = Path(args.resume)
    if not resume_path.is_file():
        if not args.run_name:
            raise SystemExit(
                f"'{args.resume}' is not a file. Add --run-name <run>, or pass the full checkpoint path."
            )
        resume_path = CHECKPOINTS_DIR / args.run_name / args.resume
    cfg_path = resume_path.parent / "run_config.json"
    if not cfg_path.is_file():
        return
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    for key in (
        "data_dir",
        "run_name",
        "blocks",
        "d_model",
        "n_heads",
        "context_length",
        "batch_size",
        "grad_accum",
        "max_steps",
        "warmup_steps",
        "lr",
        "min_lr",
        "weight_decay",
        "grad_clip",
    ):
        if key in cfg and getattr(args, key, None) is None:
            setattr(args, key, cfg[key])
    if args.vocab is None and "vocab_path" in cfg:
        args.vocab = cfg["vocab_path"]
    if args.merges is None and "merges_path" in cfg:
        args.merges = cfg["merges_path"]


def _apply_default_hparams(args) -> None:
    """Fill any unset hyperparameters with standard defaults."""
    defaults = {
        "run_name": "default",
        "blocks": 4,
        "d_model": 256,
        "n_heads": 4,
        "context_length": 64,
        "batch_size": 8,
        "grad_accum": 4,
        "max_steps": 5000,
        "warmup_steps": 200,
        "lr": 3e-4,
        "min_lr": 3e-5,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
    }
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)


def _resolve_tokenizer_paths(args, meta: dict) -> tuple[Path, Path]:
    """Resolve tokenizer vocab/merges from CLI overrides or dataset meta.json."""
    if args.vocab and args.merges:
        vocab_p, merges_p = Path(args.vocab), Path(args.merges)
        if not vocab_p.is_file():
            vocab_p = ROOT_DIR / args.vocab
        if not merges_p.is_file():
            merges_p = ROOT_DIR / args.merges
        return vocab_p, merges_p
    if args.tokenizer:
        return resolve_tokenizer_dir(args.tokenizer)
    if "vocab_path" in meta and "merges_path" in meta:
        vocab_p = Path(meta["vocab_path"])
        merges_p = Path(meta["merges_path"])
        if not vocab_p.is_file():
            vocab_p = ROOT_DIR / meta["vocab_path"]
        if not merges_p.is_file():
            merges_p = ROOT_DIR / meta["merges_path"]
        if vocab_p.is_file() and merges_p.is_file():
            return vocab_p, merges_p

    available = list_tokenizers()
    if len(available) == 1:
        return available[0] / "vocab.json", available[0] / "merges.json"
    raise FileNotFoundError(
        "Could not auto-detect tokenizer. Pass --tokenizer <name> (or --vocab and --merges)."
    )


def _run_exists(run_name: str) -> bool:
    run_dir = CHECKPOINTS_DIR / run_name
    return (run_dir / "latest.npz").is_file() or (run_dir / "best.npz").is_file()


def _format_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable duration (e.g. 1h 23m or 4m 12s)."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def train(args) -> None:
    """Run or resume GPT training."""
    ensure_project_dirs()
    _load_resume_config(args)
    _apply_default_hparams(args)
    if not args.data_dir:
        raise SystemExit("--data-dir is required unless resuming from a run with run_config.json.")
    data_dir = resolve_data_dir(args.data_dir)
    train_data, val_data, meta = load_dataset(data_dir)
    vocab_path, merges_path = _resolve_tokenizer_paths(args, meta)

    tokenizer = Tokenizer.from_files(
        vocab_path=str(vocab_path),
        merges_path=str(merges_path),
        special_tokens=["<|endoftext|>"],
    )
    assert meta["vocab_size"] == len(tokenizer.vocab), "Vocab size mismatch!"

    run_ckpt_dir = CHECKPOINTS_DIR / args.run_name
    run_log_dir = LOGS_DIR / args.run_name
    if not args.resume and _run_exists(args.run_name):
        raise SystemExit(
            f"Run '{args.run_name}' already has checkpoints. Resume it or choose another --run-name."
        )
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "run_name": args.run_name,
        "data_dir": rel_path(data_dir),
        "vocab_path": rel_path(vocab_path),
        "merges_path": rel_path(merges_path),
        "vocab_size": meta["vocab_size"],
        "blocks": args.blocks,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "context_length": args.context_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
    }
    with open(run_ckpt_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    model = GPT(
        vocab_size=meta["vocab_size"],
        blocks=args.blocks,
        d_model=args.d_model,
        n_heads=args.n_heads,
        ln_position="pre",
    )
    optimizer = AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            resume_path = run_ckpt_dir / args.resume
        start_step, tokens_seen, best_val_loss = load_checkpoint(
            resume_path, model, optimizer
        )
        print(
            f"Resumed from {rel_path(resume_path)} at step {start_step} "
            f"(best_val={best_val_loss:.4f})"
        )

    elif args.init_from:
        # Start from another run's weights, with a fresh optimizer and step count.
        weights = np.load(args.init_from)
        for i, (param, _) in enumerate(model.parameters()):
            param[:] = weights[f"w_{i}"]
        print(f"Loaded starting weights from {args.init_from}")

    n_params = sum(p.size for p, _ in model.parameters())
    print(
        f"Run '{args.run_name}' | params: {n_params / 1e6:.2f}M | "
        f"data: {rel_path(data_dir)} | tokenizer: {vocab_path.parent.name}"
    )

    mask = causal_mask(args.context_length)
    log_path = run_log_dir / "metrics.jsonl"
    tokens_per_step = args.batch_size * args.grad_accum * args.context_length
    current_step = start_step
    avg_step_time: float | None = None

    try:
        for step in range(start_step, args.max_steps):
            current_step = step
            t0 = time.perf_counter()

            # 1. Gradient accumulation over micro-batches
            accum_grads = [np.zeros_like(p) for p, _ in model.parameters()]
            step_loss = 0.0

            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch_size, args.context_length)
                logits = model.forward(x, mask_attention=mask)
                loss = model.loss_function.forward(logits, y)
                model.backward()

                step_loss += float(loss) / args.grad_accum
                for i, (_, grad) in enumerate(model.parameters()):
                    accum_grads[i] += grad / args.grad_accum

            # 2. Clip, schedule LR, and update weights
            grad_norm = clip_grad_norm(accum_grads, max_norm=args.grad_clip)
            lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
            optimizer.learning_rate = lr

            param_arrays = [p for p, _ in model.parameters()]
            optimizer.step(list(zip(param_arrays, accum_grads)))

            tokens_seen += tokens_per_step
            dt = time.perf_counter() - t0
            avg_step_time = (
                dt if avg_step_time is None else (0.9 * avg_step_time + 0.1 * dt)
            )
            tok_per_sec = tokens_per_step / max(dt, 1e-6)
            eta_seconds = (args.max_steps - (step + 1)) * avg_step_time
            current_step = step + 1

            # 3. Console log
            if step % args.log_interval == 0:
                print(
                    f"step {step:5d}/{args.max_steps} | loss {step_loss:.4f} | "
                    f"lr {lr:.2e} | gnorm {grad_norm:.3f} | "
                    f"{tok_per_sec:.0f} tok/s | eta {_format_duration(eta_seconds)}"
                )

            # 4. Periodic eval + sample + checkpoint
            is_last = step == args.max_steps - 1
            if is_last or (step > 0 and step % args.eval_interval == 0):
                val_loss = estimate_loss(
                    model,
                    val_data,
                    args.batch_size,
                    args.context_length,
                    mask,
                    args.eval_iters,
                )
                print(
                    f"\n=== step {step} | val_loss {val_loss:.4f} | tokens {tokens_seen:,} ==="
                )
                print(
                    generate_text(
                        model, tokenizer, args.prompt, 40, args.context_length
                    )
                )
                print("=" * 50 + "\n")

                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": step,
                                "tokens_seen": tokens_seen,
                                "train_loss": round(step_loss, 5),
                                "val_loss": round(val_loss, 5),
                                "lr": lr,
                                "grad_norm": round(grad_norm, 4),
                                "tok_per_sec": round(tok_per_sec, 1),
                            }
                        )
                        + "\n"
                    )

                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                save_checkpoint(
                    run_ckpt_dir / "latest.npz",
                    model,
                    optimizer,
                    step + 1,
                    tokens_seen,
                    best_val_loss,
                )
                if is_best:
                    save_checkpoint(
                        run_ckpt_dir / "best.npz",
                        model,
                        optimizer,
                        step + 1,
                        tokens_seen,
                        best_val_loss,
                    )
    except KeyboardInterrupt:
        print("\nTraining interrupted! Saving latest checkpoint before exit...")
        save_checkpoint(
            run_ckpt_dir / "latest.npz",
            model,
            optimizer,
            current_step,
            tokens_seen,
            best_val_loss,
        )
        print(f"Saved {rel_path(run_ckpt_dir / 'latest.npz')} at step {current_step}.")


def _build_args_namespace(**overrides) -> SimpleNamespace:
    defaults = {
        "data_dir": None,
        "run_name": "default",
        "tokenizer": None,
        "vocab": None,
        "merges": None,
        "blocks": 4,
        "d_model": 256,
        "n_heads": 4,
        "context_length": 64,
        "batch_size": 8,
        "grad_accum": 4,
        "max_steps": 5000,
        "warmup_steps": 200,
        "lr": 3e-4,
        "min_lr": 3e-5,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "log_interval": 10,
        "eval_interval": 100,
        "eval_iters": 10,
        "resume": None,
        "init_from": None,
        "prompt": "First Citizen:\n",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def run_interactive() -> None:
    """Interactive menu to start a new training run or resume an existing one."""
    ensure_project_dirs()
    while True:
        print("\n" + "=" * 46)
        print("               TRAIN / RESUME GPT")
        print("=" * 46)
        print("1. Start a new training run")
        print("2. Resume an existing training run")
        print("0. Back")
        choice = input("Choose an option: ").strip()

        if choice == "0":
            return

        if choice == "1":
            data_dir = choose_from_list(
                "Select prepared dataset (data/processed):",
                list_processed_datasets(),
                custom_label="Processed dataset directory path",
            )
            if data_dir is None:
                continue

            run_name = prompt_str("Run name", default=f"{data_dir.name}_run")
            if _run_exists(run_name):
                print(f"Run '{run_name}' already exists. Resume it or pick another name.")
                continue
            blocks = prompt_int("Transformer blocks", default=4, min_value=1)
            d_model = prompt_int("Embedding dim (d_model)", default=256, min_value=8)
            n_heads = prompt_int("Attention heads", default=4, min_value=1)
            context_length = prompt_int("Context length", default=64, min_value=4)
            batch_size = prompt_int("Micro batch size", default=8, min_value=1)
            grad_accum = prompt_int("Gradient accumulation steps", default=4, min_value=1)
            max_steps = prompt_int("Max steps", default=5000, min_value=1)
            warmup_steps = prompt_int("Warmup steps", default=min(200, max_steps // 10), min_value=0)
            lr = prompt_float("Max learning rate", default=3e-4, min_value=1e-7)
            eval_interval = prompt_int("Eval & checkpoint interval", default=100, min_value=1)
            prompt = prompt_str("Sample prompt", default="First Citizen:\n")

            args = _build_args_namespace(
                data_dir=str(data_dir),
                run_name=run_name,
                blocks=blocks,
                d_model=d_model,
                n_heads=n_heads,
                context_length=context_length,
                batch_size=batch_size,
                grad_accum=grad_accum,
                max_steps=max_steps,
                warmup_steps=warmup_steps,
                lr=lr,
                eval_interval=eval_interval,
                prompt=prompt,
            )
            train(args)
            return

        if choice == "2":
            run_dir = choose_from_list(
                "Select run to resume (models/checkpoints):",
                list_runs(),
                allow_custom=False,
            )
            if run_dir is None:
                continue

            cfg_path = run_dir / "run_config.json"
            if not cfg_path.is_file():
                print(f"Missing run_config.json in {run_dir}")
                continue
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            ckpt_file = prompt_str("Checkpoint file (latest.npz / best.npz)", default="latest.npz")
            max_steps = prompt_int("Max steps", default=cfg["max_steps"], min_value=1)
            args = _build_args_namespace(
                data_dir=cfg["data_dir"],
                run_name=cfg["run_name"],
                vocab=cfg["vocab_path"],
                merges=cfg["merges_path"],
                blocks=cfg["blocks"],
                d_model=cfg["d_model"],
                n_heads=cfg["n_heads"],
                context_length=cfg["context_length"],
                batch_size=cfg["batch_size"],
                grad_accum=cfg["grad_accum"],
                max_steps=max_steps,
                warmup_steps=cfg["warmup_steps"],
                lr=cfg["lr"],
                min_lr=cfg["min_lr"],
                weight_decay=cfg["weight_decay"],
                grad_clip=cfg["grad_clip"],
                resume=str(run_dir / ckpt_file),
            )
            train(args)
            return

        print("Invalid option.")


def main() -> None:
    ensure_project_dirs()
    if len(sys.argv) == 1:
        run_interactive()
        return

    parser = argparse.ArgumentParser(description="Train or resume GPT on memmapped tokens.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Dataset folder name under data/processed or full path (optional when --resume)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run folder name for models/checkpoints/<run> and logs/<run>",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional tokenizer name/dir override (auto-read from meta.json by default)",
    )
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--merges", default=None)
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint path or filename inside run checkpoint dir (e.g. latest.npz)",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Checkpoint to take starting weights from (same model size and tokenizer)",
    )
    parser.add_argument("--prompt", default="First Citizen:\n")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
