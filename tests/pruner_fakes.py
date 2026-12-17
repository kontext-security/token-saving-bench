"""Offline stand-ins for the SWE-Pruner tokenizer and model: no torch, no weights."""

import importlib.util
from pathlib import Path
import re
import zlib


VENDOR = Path(__file__).resolve().parents[1] / 'methods/vendor/swe-pruner'


def vendored():
    spec = importlib.util.spec_from_file_location('swe_pruner_infer_offline', VENDOR / 'swe_pruner_infer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WordTokenizer:
    """Whitespace-separated words and newlines as tokens, with character offsets."""
    pad_token_id = 0

    @staticmethod
    def spans(text):
        return [(m.start(), m.end()) for m in re.finditer(r'\S+|\n', text)]

    def __call__(self, text, add_special_tokens=False, return_attention_mask=False,
                 return_offsets_mapping=False, truncation=False):
        spans = self.spans(text)
        result = {'input_ids': [1 + zlib.crc32(text[s:e].encode()) % 1000 for s, e in spans]}
        if return_offsets_mapping:
            result['offset_mapping'] = spans
        return result

    def encode(self, text, add_special_tokens=False):
        return self(text)['input_ids']


def keyword_scorer(tokenizer):
    """Keep probability 0.9 for tokens starting with 'keep', else 0.1, independent of chunking."""
    calls = []

    def score_chunk(query, chunk, pad):
        calls.append((query, len(chunk), pad))
        spans = tokenizer.spans(chunk)
        return 0.75, [(chunk[s:e], 0.9 if chunk[s:e].startswith('keep') else 0.1) for s, e in spans], spans
    score_chunk.calls = calls
    return score_chunk


def line_pruner():
    tokenizer = WordTokenizer()
    scorer = keyword_scorer(tokenizer)
    pruner = vendored().LinePruner(tokenizer, scorer)
    pruner.calls = scorer.calls
    return pruner
