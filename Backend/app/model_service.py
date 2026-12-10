"""
The only file that knows how the model works. main.py just calls
service.generate(...), so swapping stub -> real GPT (or a new checkpoint)
never touches the API layer.
"""
import json
import sys
import threading
from typing import Protocol

from . import config


class ModelService(Protocol):
    name: str

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_k: int) -> str: ...


class StubModel:
    """Lets frontend + API be developed before the model is ready."""

    name = "stub"

    def generate(self, prompt, max_new_tokens, temperature, top_k):
        return f"[stub reply] you said: {prompt}"


class GPTModel:
    """
    Real model. Uses the ML teammate's files directly:
      Model/GPT_classes.py   (main_GPT + token classes)
      Model/dataset/High Quality Dataset.csv   (vocab is rebuilt from it, same as their model.py)
      Model/saved weights/llm_weight_epoch25.path
    Generation is done here (not with their `inference` class) so sampling uses real vocab ids.
    """

    name = "gpt"
    SOS, NULL, EOS = 0, 1, 2
    MAX_CONTEXT = 260  # training sequence length

    def __init__(self):
        import pandas as pd
        import torch

        sys.path.insert(0, str(config.MODEL_DIR))
        from GPT_classes import main_GPT, token  # noqa: E402  (ML teammate's module)

        self.torch = torch

        tok = token(pd.read_csv(config.DATASET_PATH), config.TRAIN_ROWS)
        tok.processing()  # builds the word -> id dictionary only
        self.vocab = tok.get_dictionary()
        self.id_to_word = {i: w for w, i in self.vocab.items()}

        self.model = main_GPT(tok.dict_size(), config.MODEL_DIM, config.MODEL_HEADS, config.MODEL_BLOCKS)
        state = torch.load(config.WEIGHTS_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self._lock = threading.Lock()  # one generation at a time

    def generate(self, prompt, max_new_tokens, temperature, top_k):
        torch = self.torch
        ids = [self.SOS] + [self.vocab.get(w, self.NULL) for w in prompt.lower().split()]
        new_ids = []

        with self._lock, torch.no_grad():
            for _ in range(max_new_tokens):
                x = torch.tensor([ids[-self.MAX_CONTEXT:]])
                logits = self.model(x)[0, -1]
                vals, idx = torch.topk(logits, min(top_k, logits.numel()))
                probs = torch.softmax(vals / temperature, dim=-1)
                nxt = idx[torch.multinomial(probs, 1)].item()  # map back to a real vocab id
                if nxt == self.EOS:
                    break
                ids.append(nxt)
                new_ids.append(nxt)

        specials = {self.SOS, self.NULL, self.EOS}
        return " ".join(self.id_to_word[i] for i in new_ids if i not in specials)


def load_model() -> ModelService:
    if config.MODEL_BACKEND == "gpt":
        return GPTModel()
    return StubModel()
