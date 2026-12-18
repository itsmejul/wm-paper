"""Fixed-size KGW LeftHash watermarking with one previous token."""

import hashlib
from itertools import groupby

import torch
from transformers import (
    LogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    set_seed,
)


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


@torch.inference_mode()
def paraphrase_kgw(
    text, tokenizer, model, config, hash_key, gamma, delta, seed, *,
    filter_before_watermark=False, post_sampling=None,
):
    """Generate one paraphrase with the SourceTag prompt and length policy."""
    from src.util.watermark import PRE_PARAPHRASED, PROMPT, paraphrase_max_new_tokens

    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        **config.get("chat_template_kwargs", {}),
    ) + PRE_PARAPHRASED
    max_tokens = paraphrase_max_new_tokens(text, prompt, tokenizer, config)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    temperature = config["temperature_watermark"]
    top_k = config["top_k_watermark"]
    top_p = config["top_p_watermark"]
    processors = []
    if filter_before_watermark:
        # Explicit pre-bias filters for the paper corpus.
        if temperature != 1.0:
            processors.append(TemperatureLogitsWarper(float(temperature)))
        if top_k:
            processors.append(TopKLogitsWarper(top_k))
        if top_p < 1.0:
            processors.append(TopPLogitsWarper(top_p))
        # Disable the native sampling filters so they are not applied a second time.
        temperature, top_k, top_p = 1.0, 0, 1.0
    if post_sampling is not None:
        temperature = post_sampling["temperature"]
        top_k = post_sampling["top_k"]
        top_p = post_sampling["top_p"]
    processors.append(KGWLogitsProcessor(
        model.config.get_text_config().vocab_size, model.device, hash_key, gamma, delta
    ))

    set_seed(seed)
    output = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_beams=1,
        num_return_sequences=1,
        repetition_penalty=1.0,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_tokens,
        logits_processor=processors,
    )
    continuation = output[0, inputs.input_ids.shape[1]:].tolist()
    paraphrase = tokenizer.decode(continuation, skip_special_tokens=True).strip()
    return paraphrase, len(continuation) == max_tokens


def count_green_bigrams(text_tokens, hash_keys, vocab_size, gamma, device, *, cache=None):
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

    totals = [len(pairs) for pairs in bigrams]
    if not unique_bigrams:
        return torch.zeros((len(text_tokens), len(hash_keys)), dtype=torch.int32).numpy(), totals
    del bigrams, pair_index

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
    import numpy as np
    counts = np.empty((len(hash_keys), len(text_tokens)), dtype=np.int32)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(hash_keys), 50):
        block = counts[start:start + 50]
        path = cache / f"{start}.npy" if cache else None
        if path and path.is_file():
            saved = np.load(path, allow_pickle=False)
            if saved.shape != block.shape or saved.dtype != block.dtype:
                raise ValueError(f"Invalid verification checkpoint {path}")
            block[:] = saved
            continue
        scores = torch.zeros(block.shape, dtype=torch.int32, device=device)
        for index, hash_key in enumerate(hash_keys[start:start + 50]):
            for previous_token, span in contexts:
                green = _green_ids(previous_token, hash_key, vocab_size, green_size, rng)
                green_mask.zero_().scatter_(0, green, True)
                hits[span] = green_mask[targets[span]]
            scores[index].scatter_add_(0, doc_ids, hits[pair_ids].to(torch.int32))
        block[:] = scores.cpu().numpy()
        if path:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, block)
            tmp.replace(path)
            print(f"Verified {start + len(block)}/{len(hash_keys)} keys", flush=True)
    return counts.T, totals
