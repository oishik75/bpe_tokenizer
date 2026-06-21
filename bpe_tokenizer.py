"""Byte Pair Encoding (BPE) tokenizer operating on UTF-8 bytes.

Training learns merge rules from a corpus; encoding applies those merges
greedily to compress byte sequences into vocabulary token IDs.
"""


class BytePairEncoder:
    """A byte-level BPE tokenizer with a fixed vocabulary size."""

    def __init__(self, vocab_size):
        """Initialize the tokenizer and reserve IDs 0-255 for raw bytes.

        Args:
            vocab_size: Total vocabulary size. Must be at least 256; IDs 256+
                are assigned to merged tokens as training progresses.
        """
        self.merges = {}
        assert vocab_size >= 256, "Vocabulary size must be at least 256."
        self.vocab_size = vocab_size
        self.n_merges = vocab_size - 256
        # Each byte value maps to a single-byte token.
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

    def _get_count(self, tokens):
        """Count adjacent token pairs in a sequence.

        Args:
            tokens: List of token IDs (bytes or merged tokens).

        Returns:
            Dict mapping (token_a, token_b) pairs to occurrence counts.
        """
        count = {}

        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in count:
                count[pair] += 1
            else:
                count[pair] = 1
        return count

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

    def train(self, text, verbose=False):
        """Learn BPE merge rules from a corpus.

        Repeatedly merges the most frequent adjacent pair until n_merges merges
        are learned or no pairs remain. Training stops early if the corpus is
        too short to support further merges.

        Args:
            text: Input string to train on (UTF-8 encoded internally).
            verbose: If True, print each merge and its frequency.
        """
        tokens = list(text.encode("utf-8"))
        for _ in range(self.n_merges):
            count = self._get_count(tokens)
            if not count:
                break

            # Pick the highest-frequency pair; ties break by dict iteration order.
            best_pair = max(count, key=count.get)
            self.merges[best_pair] = len(self.merges) + 256
            self.vocab[self.merges[best_pair]] = (
                self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            )
            if verbose:
                print(
                    f"Merge {best_pair} -> {self.merges[best_pair]} "
                    f"(count: {count[best_pair]})"
                )
            tokens = self._merge_pair(tokens, best_pair)

    def encode(self, text):
        """Encode UTF-8 text into a list of vocabulary token IDs.

        Applies learned merges greedily: at each step, merge the adjacent pair
        that was learned earliest in training (lowest merge index).

        Args:
            text: Input string to encode.

        Returns:
            List of token IDs representing the compressed byte sequence.
        """
        tokens = list(text.encode("utf-8"))

        while len(tokens) > 1:
            counts = self._get_count(tokens)
            # Prefer the pair merged earliest during training (lowest ID).
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            tokens = self._merge_pair(tokens, pair)

        return tokens

    def decode(self, ids):
        """Decode token IDs back into a UTF-8 string.

        Args:
            ids: List of token IDs produced by encode().

        Returns:
            Decoded text. Invalid UTF-8 byte sequences are replaced with U+FFFD.

        Raises:
            KeyError: If any ID is not in the vocabulary.
        """
        byte_string = b"".join(self.vocab[id_] for id_ in ids)
        return byte_string.decode("utf-8", errors="replace")


if __name__ == "__main__":
    with open("data/unicode_text.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print("length:", len(text))
    bpe = BytePairEncoder(vocab_size=276)

    bpe.train(text, verbose=True)

    encoded = bpe.encode(text)
    print("encoded length:", len(encoded))
    print("compression ratio:", len(text.encode("utf-8")) / len(encoded))

    decoded = bpe.decode(encoded)
    print("decoded length:", len(decoded))
    print("decoded == original:", decoded == text)

    print("-------Simple test:--------")
    text = "Hello, world!"
    decoded = bpe.decode(bpe.encode(text))
    print("original:", text)
    print("decoded: ", decoded)

    print("--------Validation test:--------")
    valtext = (
        "Many common characters, including numerals, punctuation, and other "
        "symbols, are unified within the standard and are not treated as "
        "specific to any given writing system. Unicode encodes thousands of "
        "emoji, with the continued development thereof conducted by the "
        "Consortium as a part of the standard.[4] Moreover, the widespread "
        "adoption of Unicode was in large part responsible for the initial "
        "popularization of emoji outside of Japan. Unicode is ultimately "
        "capable of encoding more than 1.1 million characters."
    )
    valtext_encoded = bpe.encode(valtext)
    valtext_decoded = bpe.decode(valtext_encoded)
    print("Validation text decoded == original:", valtext_decoded == valtext)
