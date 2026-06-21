# BPE Tokenizer

Educational implementations of **Byte Pair Encoding (BPE)** tokenizers in Python. The project includes a minimal byte-level tokenizer and a GPT-style tokenizer with regex pre-tokenization, special tokens, and save/load support.

## Overview

Both tokenizers operate on **UTF-8 bytes** rather than characters. IDs 0–255 always represent raw byte values; IDs 256+ are learned during training by repeatedly merging the most frequent adjacent byte/token pairs.

| Module | Class | Description |
|--------|-------|-------------|
| `bpe_tokenizer.py` | `BytePairEncoder` | Simple byte-level BPE on the full text |
| `gpt_tokenizer.py` | `GPTTokenizer` | GPT-style BPE with regex pre-tokenization, special tokens, and persistence |

### How BPE works

1. **Train** — Start with 256 byte tokens. Count adjacent pairs in the corpus, merge the most frequent pair, assign it a new ID, and repeat until the vocabulary reaches the target size.
2. **Encode** — Split text into bytes, then greedily apply learned merges (earliest-learned merge wins when multiple pairs are available).
3. **Decode** — Look up each token ID as bytes, concatenate, and decode as UTF-8.

`GPTTokenizer` adds a **regex pre-tokenization** step (matching OpenAI tiktoken) so merges never cross chunk boundaries — for example, a word and the space before the next word stay in separate chunks.

## Project structure

```
bpe_tokenizer/
├── bpe_tokenizer.py          # Simple byte-level BPE
├── gpt_tokenizer.py          # GPT-style tokenizer with save/load
├── test_gpt_tokenizer.py     # Unit tests for GPTTokenizer
├── requirements.txt          # Python dependencies
├── data/
│   ├── unicode_text.txt      # Sample Unicode corpus
│   └── HP_1.txt … HP_4.txt   # Harry Potter book text for demos
└── tokenizer_checkpoints/    # Saved tokenizer JSON files (created at runtime)
```

## Setup

Requires Python 3.10+.

```bash
python -m venv bpe_env

# Windows
bpe_env\Scripts\activate

# macOS / Linux
source bpe_env/bin/activate

pip install -r requirements.txt
```

Dependencies: [`regex`](https://pypi.org/project/regex/) (used by `GPTTokenizer` for Unicode-aware pre-tokenization patterns).

## Usage

### Simple BPE (`BytePairEncoder`)

```python
from bpe_tokenizer import BytePairEncoder

bpe = BytePairEncoder(vocab_size=276)
bpe.train("hello world hello world", verbose=True)

encoded = bpe.encode("hello world")
decoded = bpe.decode(encoded)
print(decoded)  # "hello world"
```

Run the built-in demo:

```bash
python bpe_tokenizer.py
```

### GPT-style tokenizer (`GPTTokenizer`)

```python
from gpt_tokenizer import GPTTokenizer, GPT4_SPLIT_PATTERN

tokenizer = GPTTokenizer(regex_pattern=GPT4_SPLIT_PATTERN)
tokenizer.train(corpus_text, vocab_size=500)

encoded = tokenizer.encode("Hello, world!")
decoded = tokenizer.decode(encoded)
```

Run the built-in demo (Unicode sample + Harry Potter train/save/load test):

```bash
python gpt_tokenizer.py
```

The Harry Potter demo trains on `data/HP_1.txt`, saves to `tokenizer_checkpoints/hp_tokenizer.json`, loads the checkpoint, and encodes/decodes `data/HP_2.txt`.

### Special tokens

```python
tokenizer = GPTTokenizer()
tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
tokenizer.train(corpus_text, vocab_size=502)  # 256 bytes + 2 special + 244 merges

# Recognize special tokens during encoding
ids = tokenizer.encode("Hello<|endoftext|>", allowed_special_tokens="all")

# Raise if a special token appears in input
tokenizer.encode(text, allowed_special_tokens="none_raise")

# Encode special token strings as ordinary text
tokenizer.encode(text, allowed_special_tokens="none")

# Allow a subset
tokenizer.encode(text, allowed_special_tokens={"<|endoftext|>"})
```

Special tokens added **before** `train()` count toward `vocab_size`. Added **after** training, they receive IDs beyond the trained vocabulary.

### Save and load

```python
tokenizer.save("tokenizer_checkpoints/my_tokenizer.json")

loaded = GPTTokenizer.load("tokenizer_checkpoints/my_tokenizer.json")
assert loaded.encode("test") == tokenizer.encode("test")
```

Saved files are JSON with the regex pattern, special tokens, merge rules, and vocabulary entries (non-byte tokens stored as base64).

## Tests

```bash
python -m unittest test_gpt_tokenizer.py -v
```

Tests cover encode/decode round-trips, training behavior, special tokens, regex patterns, save/load, and error handling.

## Key differences between tokenizers

| Feature | `BytePairEncoder` | `GPTTokenizer` |
|---------|-------------------|----------------|
| Pre-tokenization | None (whole text) | Regex (GPT-2 / GPT-4 patterns) |
| Special tokens | No | Yes |
| Save / load | No | Yes (`JSON`) |
| Vocab size set | At init | At train time |
| Idempotent training | No | Yes (replaces prior merges) |

## References

- [Byte Pair Encoding paper](https://arxiv.org/abs/1508.07909)
- [Let's build the GPT Tokenizer (Andrej Karpathy)](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s) — video walkthrough of BPE and GPT-style tokenization
- [minbpe (Andrej Karpathy)](https://github.com/karpathy/minbpe/tree/master) — minimal, educational BPE implementation this project is modeled after
- [OpenAI tiktoken](https://github.com/openai/tiktoken) — regex patterns used by `GPTTokenizer`
