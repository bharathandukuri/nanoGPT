"""Chat with a fine-tuned run: python src/chat.py chat"""

import sys

from generate import generate_text, load_model_from_run
from paths import CHECKPOINTS_DIR


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "chat"
    model, tokenizer, cfg = load_model_from_run(CHECKPOINTS_DIR / run)
    print("Type 'exit' to quit.")

    while True:
        message = input("\nYou: ").strip()
        if message.lower() in ("exit", "quit"):
            break
        prompt = f"User: {message}\nBot:"
        output = generate_text(
            model, tokenizer, prompt, 1000, cfg["context_length"], temperature=0.3
        )
        reply = output[len(prompt) :].split("<|endoftext|>")[0].split("User:")[0]
        print("Bot:", reply.strip())


if __name__ == "__main__":
    main()
