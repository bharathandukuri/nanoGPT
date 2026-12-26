"""Shared project paths, discovery helpers, and interactive CLI prompts."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TOKENIZERS_DIR = ROOT_DIR / "models" / "tokenizers"
CHECKPOINTS_DIR = ROOT_DIR / "models" / "checkpoints"
LOGS_DIR = ROOT_DIR / "logs"


def ensure_project_dirs() -> None:
    """Create standard project data, model, and log directories if missing."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        TOKENIZERS_DIR,
        CHECKPOINTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def list_raw_files() -> list[Path]:
    """Return sorted raw text files under data/raw."""
    if not DATA_RAW_DIR.is_dir():
        return []
    return sorted(p for p in DATA_RAW_DIR.iterdir() if p.is_file())


def list_tokenizers() -> list[Path]:
    """Return tokenizer directories containing vocab.json and merges.json."""
    if not TOKENIZERS_DIR.is_dir():
        return []
    return sorted(
        p
        for p in TOKENIZERS_DIR.iterdir()
        if p.is_dir() and (p / "vocab.json").is_file() and (p / "merges.json").is_file()
    )


def list_processed_datasets() -> list[Path]:
    """Return prepared dataset directories containing train.bin, val.bin, and meta.json."""
    if not DATA_PROCESSED_DIR.is_dir():
        return []
    return sorted(
        p
        for p in DATA_PROCESSED_DIR.iterdir()
        if p.is_dir()
        and (p / "train.bin").is_file()
        and (p / "val.bin").is_file()
        and (p / "meta.json").is_file()
    )


def list_runs() -> list[Path]:
    """Return checkpoint run directories containing latest.npz or best.npz."""
    if not CHECKPOINTS_DIR.is_dir():
        return []
    return sorted(
        p
        for p in CHECKPOINTS_DIR.iterdir()
        if p.is_dir() and ((p / "latest.npz").is_file() or (p / "best.npz").is_file())
    )


def resolve_raw_file(name_or_path: str) -> Path:
    """Resolve a raw file either by path or filename inside data/raw."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    in_raw = DATA_RAW_DIR / name_or_path
    if in_raw.is_file():
        return in_raw
    raise FileNotFoundError(f"Raw text file not found: {name_or_path}")


def resolve_tokenizer_dir(name_or_dir: str) -> tuple[Path, Path]:
    """Resolve a tokenizer name or directory into (vocab.json, merges.json) paths."""
    candidate = Path(name_or_dir)
    if not candidate.is_dir():
        candidate = TOKENIZERS_DIR / name_or_dir
    vocab_path = candidate / "vocab.json"
    merges_path = candidate / "merges.json"
    if not vocab_path.is_file() or not merges_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer directory '{name_or_dir}' must contain vocab.json and merges.json"
        )
    return vocab_path, merges_path


def resolve_data_dir(name_or_dir: str) -> Path:
    """Resolve a processed dataset by path or folder name inside data/processed."""
    candidate = Path(name_or_dir)
    if candidate.is_dir() and (candidate / "meta.json").is_file():
        return candidate
    in_processed = DATA_PROCESSED_DIR / name_or_dir
    if in_processed.is_dir() and (in_processed / "meta.json").is_file():
        return in_processed
    raise FileNotFoundError(f"Processed dataset not found: {name_or_dir}")


def rel_path(path: Path) -> str:
    """Format a path relative to project root when inside it."""
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def prompt_str(label: str, default: str | None = None) -> str:
    """Read a string from stdin with an optional default."""
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{label}{suffix}: ").strip()
    if not value and default is not None:
        return default
    return value


def prompt_int(label: str, default: int | None = None, min_value: int | None = None) -> int:
    """Read an integer from stdin with validation and an optional default."""
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"{label}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = int(raw)
            if min_value is not None and value < min_value:
                print(f"Please enter an integer >= {min_value}.")
                continue
            return value
        except ValueError:
            print("Please enter a valid integer.")


def prompt_float(
    label: str, default: float | None = None, min_value: float | None = None
) -> float:
    """Read a float from stdin with validation and an optional default."""
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"{label}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = float(raw)
            if min_value is not None and value < min_value:
                print(f"Please enter a number >= {min_value}.")
                continue
            return value
        except ValueError:
            print("Please enter a valid number.")


def prompt_yes_no(label: str, default: bool = True) -> bool:
    """Read a yes/no response from stdin."""
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{label} {hint}: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("Please enter 'y' or 'n'.")


def choose_from_list(
    title: str,
    items: list[Path],
    allow_custom: bool = True,
    custom_label: str = "Enter a custom path",
) -> Path | None:
    """Display numbered path choices and return the selected Path, or None on back."""
    print(f"\n{title}")
    if items:
        for idx, item in enumerate(items, start=1):
            print(f"  {idx}. {item.name} ({rel_path(item)})")
    else:
        print("  (none found)")

    if allow_custom:
        print("  c. Enter custom path")
    print("  0. Back")

    while True:
        choice = input("Choose: ").strip()
        if choice == "0":
            return None
        if allow_custom and choice.lower() == "c":
            custom = input(f"{custom_label}: ").strip()
            if custom:
                return Path(custom)
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(items):
                return items[idx - 1]
        print("Invalid selection. Try again.")
