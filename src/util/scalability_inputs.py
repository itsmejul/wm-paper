"""Shared deterministic inputs for the standalone scalability controls."""
import hashlib
import json
import random

from src.util.filereader import HELDOUT_START, HELDOUT_END


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def select_indices(total, n):
    """Match load_subset(seed=48) and the evaluation subsampling seed=1234."""
    pool = [i for i in range(total) if not HELDOUT_START <= i < HELDOUT_END]
    if not 0 < n <= len(pool):
        raise ValueError(f'Invalid corpus size {n} for pool of {len(pool)}')
    training = sorted(random.Random(48).sample(pool, len(pool))[:n])
    evaluation = (sorted(random.Random(1234).sample(range(n), 1000))
                  if n > 1000 else list(range(n)))
    return training, [training[i] for i in evaluation]
