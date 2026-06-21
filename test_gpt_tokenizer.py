"""Tests for gpt_tokenizer.GPTTokenizer."""

import tempfile
import unittest
from pathlib import Path

from gpt_tokenizer import GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN, GPTTokenizer


def trained_tokenizer(corpus="hello world hello", vocab_size=260, **kwargs):
    """Build a tokenizer trained on a small default corpus."""
    tokenizer = GPTTokenizer(**kwargs)
    tokenizer.train(corpus, vocab_size=vocab_size)
    return tokenizer


class TestEncodeDecodeRoundtrip(unittest.TestCase):
    def test_simple_text(self):
        tokenizer = trained_tokenizer()
        text = "Hello, world! This is a test."
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)

    def test_empty_string(self):
        tokenizer = trained_tokenizer(corpus="hello", vocab_size=256)
        self.assertEqual(tokenizer.encode_simple(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_unicode(self):
        tokenizer = trained_tokenizer(corpus="世界 hello 世界", vocab_size=264)
        text = "unicode: 世界"
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)

    def test_whitespace(self):
        tokenizer = trained_tokenizer()
        text = "  spaces  "
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)

    def test_repeated_corpus_phrase(self):
        tokenizer = trained_tokenizer(corpus="hello world hello", vocab_size=260)
        text = "hello world hello"
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)


class TestTraining(unittest.TestCase):
    def test_vocab_size_without_special_tokens(self):
        tokenizer = trained_tokenizer(corpus="hello", vocab_size=258)
        self.assertEqual(len(tokenizer.vocab), 258)
        self.assertEqual(len(tokenizer.merges), 2)

    def test_train_is_idempotent(self):
        tokenizer = GPTTokenizer()
        tokenizer.train("hello", vocab_size=258)
        first_merges = dict(tokenizer.merges)
        first_vocab_size = len(tokenizer.vocab)

        tokenizer.train("world", vocab_size=258)
        self.assertEqual(len(tokenizer.merges), len(first_merges))
        self.assertEqual(len(tokenizer.vocab), first_vocab_size)

    def test_retrain_same_corpus_reproduces_merges(self):
        tokenizer = GPTTokenizer()
        tokenizer.train("hello hello", vocab_size=260)
        first_merges = dict(tokenizer.merges)

        tokenizer.train("hello hello", vocab_size=260)
        self.assertEqual(tokenizer.merges, first_merges)

    def test_vocab_size_too_small_with_special_tokens(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>"])
        with self.assertRaises(AssertionError):
            tokenizer.train("x", vocab_size=256)

    def test_early_stop_when_no_pairs_remain(self):
        tokenizer = GPTTokenizer()
        tokenizer.train("a", vocab_size=300)
        self.assertLess(len(tokenizer.merges), 300 - 256)


class TestSpecialTokens(unittest.TestCase):
    def test_add_before_train_counts_toward_vocab_size(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens([f"<|t{i}|>" for i in range(5)])
        tokenizer.train("test data", vocab_size=265)

        self.assertEqual(len(tokenizer.vocab), 265)
        self.assertEqual(list(tokenizer.special_tokens.values()), list(range(256, 261)))
        self.assertEqual(max(tokenizer.merges.values()), 264)

    def test_add_after_train(self):
        tokenizer = trained_tokenizer(corpus="test", vocab_size=258)
        vocab_after_train = len(tokenizer.vocab)

        tokenizer.add_special_tokens(["<|special|>"])
        self.assertEqual(tokenizer.special_tokens["<|special|>"], vocab_after_train)

    def test_duplicate_special_tokens_ignored(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>", "<|a|>"])
        self.assertEqual(len(tokenizer.special_tokens), 1)

    def test_encode_all_roundtrip(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
        tokenizer.train("abc def", vocab_size=260)
        text = "abc<|endoftext|>def"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text, "all")), text)

    def test_encode_none_treats_special_as_literal(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>"])
        tokenizer.train("abc", vocab_size=258)
        text = "abc<|a|>def"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text, "none")), text)

    def test_encode_none_raise_rejects_special_token(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>"])
        tokenizer.train("abc", vocab_size=258)
        with self.assertRaises(ValueError):
            tokenizer.encode("abc<|a|>def", "none_raise")

    def test_encode_partial_allow_set(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>", "<|b|>"])
        tokenizer.train("x", vocab_size=258)
        text = "<|a|>middle<|b|>"
        encoded = tokenizer.encode(text, {"<|a|>"})
        self.assertEqual(encoded[0], tokenizer.special_tokens["<|a|>"])
        self.assertNotIn(tokenizer.special_tokens["<|b|>"], encoded)

    def test_adjacent_special_tokens(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>"])
        tokenizer.train("x", vocab_size=257)
        text = "<|a|>middle<|a|>"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text, "all")), text)

    def test_overlapping_special_token_longer_match(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<ab>", "<a>"])
        tokenizer.train("x", vocab_size=258)
        encoded = tokenizer.encode("<ab>", "all")
        self.assertEqual(encoded, [tokenizer.special_tokens["<ab>"]])


class TestEncodeOptions(unittest.TestCase):
    def test_invalid_allowed_special_tokens(self):
        tokenizer = trained_tokenizer(corpus="x", vocab_size=256)
        with self.assertRaises(ValueError):
            tokenizer.encode("hi", allowed_special_tokens="invalid")

    def test_empty_allowed_set_uses_encode_simple(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|a|>"])
        tokenizer.train("hello", vocab_size=258)
        text = "hello"
        self.assertEqual(
            tokenizer.encode(text, set()),
            tokenizer.encode_simple(text),
        )


class TestDecodeErrors(unittest.TestCase):
    def test_unknown_token_id(self):
        tokenizer = trained_tokenizer(corpus="x", vocab_size=256)
        with self.assertRaises(ValueError):
            tokenizer.decode([9999])


class TestRegexPatterns(unittest.TestCase):
    def test_gpt2_pattern_roundtrip(self):
        tokenizer = trained_tokenizer(
            corpus="the quick brown fox",
            vocab_size=270,
            regex_pattern=GPT2_SPLIT_PATTERN,
        )
        text = "the quick brown"
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)

    def test_gpt4_pattern_roundtrip(self):
        tokenizer = trained_tokenizer(
            corpus="Hello world 123",
            vocab_size=264,
            regex_pattern=GPT4_SPLIT_PATTERN,
        )
        text = "Hello world 123!"
        self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)

    def test_chunk_boundary_no_cross_chunk_merge(self):
        tokenizer = GPTTokenizer(regex_pattern=GPT2_SPLIT_PATTERN)
        tokenizer.train("the quick brown fox", vocab_size=270)
        for text in ("the quick", "quick brown", "the quick brown"):
            with self.subTest(text=text):
                self.assertEqual(tokenizer.decode(tokenizer.encode_simple(text)), text)


class TestSaveLoad(unittest.TestCase):
    def test_save_load_roundtrip(self):
        tokenizer = GPTTokenizer()
        tokenizer.add_special_tokens(["<|endoftext|>"])
        tokenizer.train("hello world hello", vocab_size=262)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenizer.json"
            tokenizer.save(path)
            loaded = GPTTokenizer.load(path)

        self.assertEqual(loaded.regex_pattern, tokenizer.regex_pattern)
        self.assertEqual(loaded.special_tokens, tokenizer.special_tokens)
        self.assertEqual(loaded.merges, tokenizer.merges)
        self.assertEqual(loaded.vocab, tokenizer.vocab)

    def test_loaded_tokenizer_encodes_same_as_original(self):
        tokenizer = GPTTokenizer(regex_pattern=GPT4_SPLIT_PATTERN)
        tokenizer.add_special_tokens(["<|a|>"])
        tokenizer.train("Hello world", vocab_size=260)
        text = "Hello<|a|>world"

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenizer.json"
            tokenizer.save(path)
            loaded = GPTTokenizer.load(path)

        self.assertEqual(loaded.encode(text, "all"), tokenizer.encode(text, "all"))
        self.assertEqual(loaded.decode(tokenizer.encode(text, "all")), text)

    def test_load_unsupported_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenizer.json"
            path.write_text('{"version": 99}', encoding="utf-8")
            with self.assertRaises(ValueError):
                GPTTokenizer.load(path)


class TestInternalHelpers(unittest.TestCase):
    def test_merge_pair_non_overlapping(self):
        tokenizer = GPTTokenizer()
        tokenizer.merges[(1, 2)] = 256
        result = tokenizer._merge_pair([1, 2, 1, 2, 3], (1, 2))
        self.assertEqual(result, [256, 256, 3])

    def test_get_count_accumulates_in_place(self):
        tokenizer = GPTTokenizer()
        count = {}
        tokenizer._get_count([1, 2, 1, 2], count)
        self.assertEqual(count[(1, 2)], 2)


if __name__ == "__main__":
    unittest.main()
