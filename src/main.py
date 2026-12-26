"""Unified interactive launcher for the nanoGPT workflow."""

from generate import run_interactive as run_generate_menu
from paths import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    TOKENIZERS_DIR,
    ensure_project_dirs,
    list_processed_datasets,
    list_raw_files,
    list_runs,
    list_tokenizers,
)
from prepare_data import run_interactive as run_prepare_menu
from tokenizer import run_menu as run_tokenizer_menu
from train import run_interactive as run_train_menu


def main() -> None:
    ensure_project_dirs()

    while True:
        print("\n" + "=" * 46)
        print("            NANOGPT FROM SCRATCH")
        print("=" * 46)
        print(f"  Raw corpora        : {len(list_raw_files())} ({DATA_RAW_DIR.name}/)")
        print(f"  Saved tokenizers   : {len(list_tokenizers())} ({TOKENIZERS_DIR.name}/)")
        print(f"  Prepared datasets  : {len(list_processed_datasets())} ({DATA_PROCESSED_DIR.name}/)")
        print(f"  Trained runs       : {len(list_runs())}")
        print("-" * 46)
        print("1. Tokenizer Studio (train / load / test)")
        print("2. Prepare Binary Dataset (train.bin / val.bin)")
        print("3. Train / Resume GPT")
        print("4. Generate Text")
        print("0. Exit")

        choice = input("Choose an option: ").strip()

        if choice == "1":
            run_tokenizer_menu()
        elif choice == "2":
            run_prepare_menu()
        elif choice == "3":
            run_train_menu()
        elif choice == "4":
            run_generate_menu()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Choose 0-4.")


if __name__ == "__main__":
    main()
