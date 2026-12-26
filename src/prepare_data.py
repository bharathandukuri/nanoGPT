"""Stream raw text files into uint16 train.bin / val.bin datasets."""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

from paths import (
    DATA_PROCESSED_DIR,
    choose_from_list,
    ensure_project_dirs,
    list_raw_files,
    list_tokenizers,
    prompt_float,
    prompt_str,
    rel_path,
    resolve_raw_file,
    resolve_tokenizer_dir,
)
from tokenizer import Tokenizer


def prepare(
    input_path: Path,
    vocab_path: Path,
    merges_path: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    chunk_bytes: int = 512 * 1024,
) -> None:
    """Tokenize a raw text file in streaming chunks into train.bin, val.bin, and meta.json."""
    tokenizer = Tokenizer.from_files(
        vocab_path=str(vocab_path),
        merges_path=str(merges_path),
        special_tokens=["<|endoftext|>"],
    )

    vocab_size = len(tokenizer.vocab)
    assert vocab_size <= 65535, f"Vocab size {vocab_size} exceeds uint16 limit"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    meta_path = out_dir / "meta.json"

    file_size = os.path.getsize(input_path)
    split_byte = int((1.0 - val_ratio) * file_size)

    bytes_read = 0
    in_val = False
    buffer: list[str] = []
    buffer_bytes = 0
    train_tokens = 0
    val_tokens = 0

    def flush(handle, text_buf: list[str]) -> int:
        if not text_buf:
            return 0
        ids = tokenizer.encode("".join(text_buf))
        handle.write(np.asarray(ids, dtype=np.uint16).tobytes())
        text_buf.clear()
        return len(ids)

    with (
        open(input_path, "r", encoding="utf-8") as infile,
        open(train_path, "wb") as train_f,
        open(val_path, "wb") as val_f,
        tqdm(total=file_size, unit="B", unit_scale=True, desc="Tokenizing") as pbar,
    ):
        for line in infile:
            line_bytes = len(line.encode("utf-8"))

            if not in_val and bytes_read + line_bytes > split_byte:
                train_tokens += flush(train_f, buffer)
                buffer_bytes = 0
                in_val = True

            buffer.append(line)
            buffer_bytes += line_bytes
            bytes_read += line_bytes
            pbar.update(line_bytes)

            if buffer_bytes >= chunk_bytes:
                if in_val:
                    val_tokens += flush(val_f, buffer)
                else:
                    train_tokens += flush(train_f, buffer)
                buffer_bytes = 0

        if in_val:
            val_tokens += flush(val_f, buffer)
        else:
            train_tokens += flush(train_f, buffer)

    meta = {
        "vocab_size": vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "dtype": "uint16",
        "source_file": rel_path(input_path),
        "vocab_path": rel_path(vocab_path),
        "merges_path": rel_path(merges_path),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Done! Saved to {rel_path(out_dir)} | "
        f"train: {train_tokens:,} tokens | val: {val_tokens:,} tokens"
    )


def run_interactive() -> None:
    """Interactive menu for preparing a binary dataset."""
    ensure_project_dirs()
    print("\n" + "=" * 46)
    print("            PREPARE BINARY DATASET")
    print("=" * 46)

    raw_file = choose_from_list(
        "1. Select raw text file (data/raw):",
        list_raw_files(),
        custom_label="Raw text file path",
    )
    if raw_file is None:
        return
    if not raw_file.is_file():
        print(f"File not found: {raw_file}")
        return

    tok_dir = choose_from_list(
        "2. Select tokenizer (models/tokenizers):",
        list_tokenizers(),
        custom_label="Tokenizer directory path",
    )
    if tok_dir is None:
        return
    try:
        vocab_path, merges_path = resolve_tokenizer_dir(str(tok_dir))
    except FileNotFoundError as error:
        print(error)
        return

    dataset_name = prompt_str("Output dataset name (under data/processed)", default=raw_file.stem)
    val_ratio = prompt_float("Validation split ratio", default=0.1, min_value=0.0)
    out_dir = DATA_PROCESSED_DIR / dataset_name

    prepare(raw_file, vocab_path, merges_path, out_dir, val_ratio=val_ratio)


def main() -> None:
    ensure_project_dirs()
    if len(sys.argv) == 1:
        run_interactive()
        return

    parser = argparse.ArgumentParser(
        description="Stream raw text into uint16 train.bin / val.bin datasets."
    )
    parser.add_argument(
        "--input", required=True, help="Filename in data/raw or path to raw .txt file"
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer folder name under models/tokenizers or directory path",
    )
    parser.add_argument("--vocab", default=None, help="Explicit path to vocab.json")
    parser.add_argument("--merges", default=None, help="Explicit path to merges.json")
    parser.add_argument(
        "--name",
        default=None,
        help="Output dataset folder name under data/processed (defaults to input stem)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Explicit output directory (overrides --name)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    input_path = resolve_raw_file(args.input)

    if args.vocab and args.merges:
        vocab_path, merges_path = Path(args.vocab), Path(args.merges)
    elif args.tokenizer:
        vocab_path, merges_path = resolve_tokenizer_dir(args.tokenizer)
    else:
        available = list_tokenizers()
        if len(available) == 1:
            vocab_path, merges_path = available[0] / "vocab.json", available[0] / "merges.json"
            print(f"Using tokenizer: {available[0].name}")
        else:
            raise SystemExit(
                "Specify --tokenizer <name> (or --vocab and --merges)."
            )

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DATA_PROCESSED_DIR / (args.name or input_path.stem)
    )
    prepare(input_path, vocab_path, merges_path, out_dir, args.val_ratio)


if __name__ == "__main__":
    main()
