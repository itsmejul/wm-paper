"""Fixed-size KGW LeftHash watermarking with one previous token."""

import hashlib
from itertools import groupby

import torch
from transformers import LogitsProcessor


def document_hash_key(document_key):
    """Derive the KGW salt from the existing SourceTag document key."""
    digest = hashlib.blake2b(
        str(document_key).encode("ascii"), digest_size=8, person=b"SourceTag KGW"
    ).digest()
    return int.from_bytes(digest, "big")


def _green_ids(previous_token, hash_key, vocab_size, green_size, rng):
    # Match Transformers' LeftHash seed and fixed-size vocabulary permutation.
    rng.manual_seed((hash_key * previous_token) % (2**64 - 1))
    return torch.randperm(vocab_size, device=rng.device, generator=rng)[:green_size]


class KGWLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size, device, hash_key, gamma, delta):
        self.vocab_size = vocab_size
        self.hash_key = hash_key
        self.green_size = int(vocab_size * gamma)
        self.delta = delta
        self.rng = torch.Generator(device=device)

    def __call__(self, input_ids, scores):
        biased_scores = scores.clone()
        for row, previous_token in enumerate(input_ids[:, -1].tolist()):
            green = _green_ids(
                previous_token, self.hash_key, self.vocab_size, self.green_size, self.rng
            )
            biased_scores[row, green] += self.delta
        return biased_scores


def count_green_bigrams(text_tokens, hash_keys, vocab_size, gamma, device):
    """Return green counts (texts × keys) and unique bigram totals per text.

    Only the supplied text is scored. Each distinct bigram in a text gets one
    vote. Reuse each key/context permutation across all texts in the batch.
    """
    bigrams = [set(zip(tokens, tokens[1:])) for tokens in text_tokens]
    unique_bigrams = sorted(set().union(*bigrams))
    pair_index = {pair: index for index, pair in enumerate(unique_bigrams)}
    doc_ids = []
    pair_ids = []
    for doc_id, pairs in enumerate(bigrams):
        doc_ids.extend([doc_id] * len(pairs))
        pair_ids.extend(pair_index[pair] for pair in pairs)

    counts = torch.zeros((len(hash_keys), len(text_tokens)), dtype=torch.int32, device=device)
    totals = [len(pairs) for pairs in bigrams]
    if not unique_bigrams:
        return counts.T.cpu().numpy(), totals

    doc_ids = torch.tensor(doc_ids, dtype=torch.long, device=device)
    pair_ids = torch.tensor(pair_ids, dtype=torch.long, device=device)
    targets = torch.tensor([token for _, token in unique_bigrams], device=device)
    contexts = []
    start = 0
    for previous_token, pairs in groupby(unique_bigrams, key=lambda pair: pair[0]):
        end = start + sum(1 for _ in pairs)
        contexts.append((previous_token, slice(start, end)))
        start = end

    rng = torch.Generator(device=device)
    green_size = int(vocab_size * gamma)
    green_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    hits = torch.empty(len(unique_bigrams), dtype=torch.bool, device=device)
    for index, hash_key in enumerate(hash_keys):
        for previous_token, span in contexts:
            green = _green_ids(previous_token, hash_key, vocab_size, green_size, rng)
            green_mask.zero_().scatter_(0, green, True)
            hits[span] = green_mask[targets[span]]
        counts[index].scatter_add_(0, doc_ids, hits[pair_ids].to(torch.int32))
    return counts.T.cpu().numpy(), totals
