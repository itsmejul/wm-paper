"""SourceTag Appendix B.2. KGW CorrectQ and Margin use detector z-score units."""

from statistics import mean

from src.util.wbr import bigram_set, wbr_result


def generation_metrics(originals, targets, answers, keys, tokenizer_name, similarities):
    wbr = wbr_result([bigram_set(t) - bigram_set(o)
                      for t, o in zip(targets, originals, strict=True)],
                     answers, keys, tokenizer_name)
    br, norm_len = [], []
    for target, answer in zip(targets, answers, strict=True):
        pairs = bigram_set(target)
        br.append(len(pairs & bigram_set(answer)) / len(pairs) if pairs else None)
        norm_len.append(len(answer) / len(target) if target else None)
    if len(similarities) != len(keys):
        raise ValueError("Misaligned sentence embeddings")
    detail = {"br": br, "norm_len": norm_len, "sem_sim": similarities}
    summary = {"mean_wbr": wbr["mean_wbr"], "wbr_valid": wbr["n_valid"]}
    for name, values in detail.items():
        valid = [v for v in values if v is not None]
        summary[f"mean_{name}"] = mean(valid) if valid else None
    return detail, wbr, summary


class GenerationDiagnostics:
    def __init__(self, tokenizer, originals, targets, keys):
        from sentence_transformers import SentenceTransformer
        self.keys = keys
        self.tokenizer = tokenizer
        self.originals = self.tokens(originals)
        self.targets = self.tokens(targets)
        self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
        self.embeddings = self.embed(targets)

    def tokens(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=64,
                                 convert_to_numpy=True, show_progress_bar=False)

    def evaluate(self, answers):
        similarities = (self.embed(answers) * self.embeddings).sum(axis=1).tolist()
        return generation_metrics(self.originals, self.targets, self.tokens(answers),
                                  self.keys, self.tokenizer.name_or_path, similarities)
