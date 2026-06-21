"""GPT-style byte-level BPE tokenizer with regex pre-tokenization.

Text is first split into chunks by a regex pattern (as in OpenAI tiktoken),
then each chunk is encoded independently with byte-level BPE. This prevents
merges from spanning chunk boundaries and matches GPT-2/GPT-4 tokenization
behavior.
"""

import base64
import json
import time
from pathlib import Path
import regex as re

# Pre-tokenization patterns from OpenAI tiktoken:
# https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


class GPTTokenizer:
    """A byte-level BPE tokenizer with regex pre-tokenization and special tokens."""

    def __init__(self, regex_pattern=GPT2_SPLIT_PATTERN):
        """Initialize the tokenizer with a regex pre-tokenization pattern.

        Args:
            regex_pattern: Pattern used to split text before BPE encoding.
                Defaults to the GPT-2 pattern; use GPT4_SPLIT_PATTERN for GPT-4.
        """
        self.regex_pattern = regex_pattern
        self.compiled_pattern = re.compile(self.regex_pattern)
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        # IDs 0-255 map to single raw bytes.
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}

    def _get_count(self, tokens, count):
        """Accumulate adjacent pair counts into count (updated in place).

        Args:
            tokens: List of token IDs.
            count: Dict to update with (token_a, token_b) -> frequency.
        """
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in count:
                count[pair] += 1
            else:
                count[pair] = 1

    def _merge_pair(self, tokens, pair):
        """Replace non-overlapping occurrences of pair with its merged token ID.

        Scans left to right so each position is merged at most once per pass.

        Args:
            tokens: Current token sequence.
            pair: Adjacent pair (a, b) to merge.

        Returns:
            New token sequence with pair replaced by self.merges[pair].
        """
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                new_tokens.append(self.merges[pair])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def add_special_tokens(self, special_tokens):
        """Register special tokens and assign each a dedicated vocabulary ID.

        Special tokens may be added before or after training. When added
        before train(), they count toward vocab_size.

        Args:
            special_tokens: Iterable of special token strings (e.g. "<|endoftext|>").
        """
        for token in special_tokens:
            if token not in self.special_tokens:
                idx = len(self.vocab)
                self.special_tokens[token] = idx
                self.inverse_special_tokens[idx] = token
                self.vocab[idx] = token.encode("utf-8")

    def _reset_merge_state(self):
        """Clear learned merges and rebuild byte + special-token vocabulary.

        Called at the start of each train() so training is idempotent.
        """
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for idx, token in self.inverse_special_tokens.items():
            self.vocab[idx] = token.encode("utf-8")

    def train(self, text, vocab_size, verbose=False):
        """Learn BPE merge rules from a corpus.

        Repeatedly merges the most frequent adjacent pair within each regex
        chunk until the vocabulary reaches vocab_size or no pairs remain.
        Calling train() again replaces any previously learned merges.

        Args:
            text: Input string to train on (UTF-8 encoded internally).
            vocab_size: Total vocabulary size: 256 byte tokens + special
                tokens + learned merges.
            verbose: If True, print each merge and its frequency.

        Raises:
            AssertionError: If vocab_size is smaller than 256 plus the number
                of registered special tokens.
        """
        min_vocab_size = 256 + len(self.special_tokens)
        assert vocab_size >= min_vocab_size, (
            f"vocab_size must be at least {min_vocab_size} "
            f"(256 byte tokens + {len(self.special_tokens)} special tokens)"
        )
        self._reset_merge_state()
        num_merges = vocab_size - min_vocab_size

        # Split the text into chunks based on the regex pattern
        text_chunks = self.compiled_pattern.findall(text)
        ids = [list(chunk.encode("utf-8")) for chunk in text_chunks]

        for _ in range(num_merges):
            count = {}
            for chunk_ids in ids:
                self._get_count(chunk_ids, count) # Count pairs in each chunk and update count inplace.

            if not count:
                break
            # Find the pair with the highest count
            pair = max(count, key=count.get)
            # Assign a new index for the merged pair
            new_idx = len(self.vocab)
            self.merges[pair] = new_idx
            self.vocab[new_idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
            # Update the ids in each chunk to reflect the merged pair
            ids = [self._merge_pair(chunk_ids, pair) for chunk_ids in ids]
            if verbose:
                print(f"Merge {pair} -> {new_idx} (count: {count[pair]})")

    def _encode_chunk(self, text_bytes):
        """Apply learned BPE merges to a single pre-tokenized byte chunk.

        At each step, merges the adjacent pair that was learned earliest
        in training (lowest merge index).

        Args:
            text_bytes: UTF-8 bytes for one regex chunk.

        Returns:
            List of token IDs for the encoded chunk.
        """
        tokens = list(text_bytes)
        while len(tokens) > 1:
            counts = {}
            self._get_count(tokens, counts)
            # Find the pair with the lowest merge index
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            # If there is no pair to merge, min will return the first element of counts since all pairs will have infinite merge index. 
            # Therefore the pair will not be in self.merges and we can break out of the loop.
            if pair not in self.merges:
                break
            tokens = self._merge_pair(tokens, pair)
        return tokens

    def encode_simple(self, text):
        """Encode text without treating any strings as special tokens.

        Args:
            text: Input string to encode.

        Returns:
            List of token IDs.
        """
        text_chunks = self.compiled_pattern.findall(text)
        encoded = []
        for chunk in text_chunks:
            encoded.extend(self._encode_chunk(chunk.encode("utf-8")))
        return encoded

    def encode(self, text, allowed_special_tokens="none_raise"):
        """Encode text, optionally recognizing registered special tokens.

        Args:
            text: Input string to encode.
            allowed_special_tokens: Controls special-token handling:
                "all" — recognize all registered special tokens.
                "none" — encode special token strings as ordinary text.
                "none_raise" — raise if any special token appears in text.
                set — recognize only the special tokens in the set.

        Returns:
            List of token IDs.

        Raises:
            ValueError: If allowed_special_tokens is invalid, or if
                none_raise is set and a disallowed special token is found.
        """
        if allowed_special_tokens == "all":
            special = self.special_tokens
        elif allowed_special_tokens == "none":
            special = {}
        elif allowed_special_tokens == "none_raise":
            special = {}
            for token in self.special_tokens:
                if token in text:
                    raise ValueError(
                        f"Special token '{token}' found in input text but not allowed."
                    )
        elif isinstance(allowed_special_tokens, set):
            special = {
                k: v for k, v in self.special_tokens.items()
                if k in allowed_special_tokens
            }
        else:
            raise ValueError("allowed_special_tokens must be 'all', 'none', 'none_raise', or a set of allowed special tokens.")
        
        if not special:
            return self.encode_simple(text) # If no special tokens are allowed, we can skip the special token handling and just encode the text directly.
        
        # Split the text into chunks based on the regex pattern, but keep special tokens as separate chunks.
        # Note: Surrounding pattern with parentheses creates a capture group, so the special tokens will be included in the resulting list of chunks.
        special_pattern = '(' + '|'.join(re.escape(token) for token in special) + ')'
        special_chunks = re.split(special_pattern, text)
        encoded = [] # Store the final encoded token ids here.
        # Iterate through the chunks and encode them. If a chunk is a special token, encode it using the special token mapping. Otherwise, encode it using the normal encoding process.
        for chunk in special_chunks:
            if chunk in special:
                encoded.append(special[chunk]) # If the chunk is a special token, encode it using the special token mapping.
            else:
                encoded.extend(self.encode_simple(chunk)) # Otherwise, encode the chunk using the normal encoding process.
        return encoded

    def decode(self, ids):
        """Decode token IDs back into a UTF-8 string.

        Args:
            ids: List of token IDs produced by encode() or encode_simple().

        Returns:
            Decoded text. Invalid UTF-8 byte sequences are replaced with U+FFFD.

        Raises:
            ValueError: If any ID is not in the vocabulary or special tokens.
        """
        byte_list = []
        for token_id in ids:
            if token_id in self.inverse_special_tokens:
                byte_list.append(self.inverse_special_tokens[token_id].encode("utf-8")) # If the id corresponds to a special token, decode it using the inverse special token mapping.
            elif token_id in self.vocab:
                byte_list.append(self.vocab[token_id]) # If the id corresponds to a byte, decode it using the byte mapping.
            else:
                raise ValueError(f"Token ID {token_id} not found in vocab or special tokens.")
        return b"".join(byte_list).decode("utf-8", errors="replace")

    def save(self, path):
        """Save tokenizer state to a JSON file.

        Persists the regex pattern, special tokens, merge rules, and
        vocabulary entries needed to encode and decode without retraining.

        Args:
            path: Output file path.
        """
        merges = [
            [pair[0], pair[1], idx]
            for pair, idx in sorted(self.merges.items(), key=lambda item: item[1])
        ]
        vocab = {
            str(idx): base64.b64encode(token_bytes).decode("ascii")
            for idx, token_bytes in self.vocab.items()
            if idx >= 256
        }
        data = {
            "version": 1,
            "regex_pattern": self.regex_pattern,
            "special_tokens": self.special_tokens,
            "merges": merges,
            "vocab": vocab,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        """Load a tokenizer from a JSON file saved by save().

        Args:
            path: Input file path.

        Returns:
            A GPTTokenizer instance restored from disk.

        Raises:
            ValueError: If the file format version is unsupported.
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if data.get("version") != 1:
            raise ValueError(f"Unsupported tokenizer file version: {data.get('version')}")

        tokenizer = cls(regex_pattern=data["regex_pattern"])
        tokenizer.special_tokens = dict(data["special_tokens"])
        tokenizer.inverse_special_tokens = {
            idx: token for token, idx in tokenizer.special_tokens.items()
        }
        tokenizer.merges = {
            (a, b): idx for a, b, idx in data["merges"]
        }
        tokenizer.vocab = {idx: bytes([idx]) for idx in range(256)}
        for idx_str, token_b64 in data["vocab"].items():
            tokenizer.vocab[int(idx_str)] = base64.b64decode(token_b64)
        return tokenizer


if __name__ == "__main__":
    with open("data/unicode_text.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print("length:", len(text))
    tokenizer = GPTTokenizer(regex_pattern=GPT4_SPLIT_PATTERN)
    
    # Train the BPE tokenizer on the input text
    tokenizer.train(text, vocab_size=300, verbose=True)
    
    # Encode the input text using the trained BPE tokenizer
    encoded = tokenizer.encode(text)
    print("encoded length:", len(encoded))
    print("compression ratio:", len(text.encode("utf-8")) / len(encoded))

    # Decode the encoded tokens
    decoded = tokenizer.decode(encoded)
    print("decoded length:", len(decoded))
    # Test that the decoded text matches the original
    print("decoded == original:", decoded == text)

    # Test with a simple string
    print("--------Simple string test:--------")
    test_string = "Hello, world! This is a test of the GPTTokenizer. Let's see how it works."
    encoded_test = tokenizer.encode(test_string)
    decoded_test = tokenizer.decode(encoded_test)
    print("original:", test_string)
    print("decoded: ", decoded_test)
    print("decoded == original:", decoded_test == test_string)

    print("--------Harry Potter save/load test:--------")
    with open("data/HP_1.txt", "r", encoding="utf-8") as f:
        hp_train_text = f.read()
    print("HP_1 length:", len(hp_train_text))

    hp_tokenizer = GPTTokenizer(regex_pattern=GPT4_SPLIT_PATTERN)
    train_start = time.perf_counter()
    hp_tokenizer.train(hp_train_text, vocab_size=500, verbose=False)
    train_elapsed = time.perf_counter() - train_start
    print(f"HP_1 training time: {train_elapsed:.2f}s")

    save_path = "tokenizer_checkpoints/hp_tokenizer.json"
    hp_tokenizer.save(save_path)
    print("saved tokenizer to:", save_path)

    loaded_tokenizer = GPTTokenizer.load(save_path)

    with open("data/HP_2.txt", "r", encoding="utf-8") as f:
        hp_test_text = f.read()
    print("HP_2 length:", len(hp_test_text))

    hp_encoded = loaded_tokenizer.encode(hp_test_text)
    hp_decoded = loaded_tokenizer.decode(hp_encoded)
    print("HP_2 encoded length:", len(hp_encoded))
    print("HP_2 compression ratio:", len(hp_test_text.encode("utf-8")) / len(hp_encoded))
    print("HP_2 decoded == original:", hp_decoded == hp_test_text)
