# Building an LLM From Scratch

A personal project focused on understanding and implementing the core concepts behind Large Language Models (LLMs) from the ground up.

The goal is to explore the mathematics, architectures, and mechanisms that power modern language models by implementing them step by step, rather than relying on high-level deep learning frameworks.

## Learning Resources & Acknowledgements

This project wouldn't have been possible without the incredible educational content and resources shared by the AI/ML community.

### YouTube

- [Green Code](https://www.youtube.com/@Green-Code) — Motivation and inspiration.
- [Umar Jamil](https://www.youtube.com/@umarjamilai) — Deep explanations of neural networks and Transformer architectures.
- [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy) — Neural networks and language models from first principles.
- [Sebastian Raschka](https://www.youtube.com/@SebastianRaschka) — Practical insights into LLM architectures and implementation.

### Research Papers & Books

- [Build a Large Language Model (From Scratch)](https://sebastianraschka.com/llms-from-scratch/) — Sebastian Raschka.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — The paper that introduced the Transformer architecture.
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — The GPT-3 research paper.

---

**Learning by building. Understanding by implementing.**

## Usage

Run all commands from the project root.

```bash
pip install -r requirements.txt

# 1. Train the tokenizer on the complete Shakespeare corpus
python src/tokenizer.py train --input shakespeare_all.txt --name shakespeare_10k --vocab-size 10000

# 2. Tokenize into train.bin / val.bin
python src/prepare_data.py --input shakespeare_all.txt --tokenizer shakespeare_10k --name shakespeare_all

# 3. Train (Ctrl+C saves a checkpoint)
python src/train.py --data-dir shakespeare_all --run-name full

# Resume an interrupted run
python src/train.py --run-name full --resume latest.npz

# 4. Generate text
python src/generate.py --run full --prompt "ROMEO:"

# Tests
python tests/test_fixes.py
```

Or run `python src/main.py` for the interactive menu.
