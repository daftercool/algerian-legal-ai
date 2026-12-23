"""Intent classifiers: TF-IDF+LR (primary baseline), embedding+LR, and a transformer inference interface."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..exceptions import ModelNotTrainedError
from ..logging_utils import get_logger
from .normalize import normalize_for_model

log = get_logger(__name__)


class IntentModel(Protocol):
    name: str
    classes_: list[str]

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfIntentClassifier:
    """Word + char n-gram TF-IDF -> Logistic Regression. Char n-grams help with Darja/Arabizi spelling variation."""

    name = "tfidf_logreg"

    def __init__(self, C: float = 10.0, seed: int = 42):
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                    token_pattern=r"(?u)[\w']+")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1)
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)
        self.classes_: list[str] = []
        self._fitted = False

    @staticmethod
    def _prep(texts: Sequence[str]) -> list[str]:
        return [normalize_for_model(t) for t in texts]

    def _feats(self, texts: Sequence[str], fit: bool = False):
        p = self._prep(texts)
        if fit:
            return hstack([self.word.fit_transform(p), self.char.fit_transform(p)]).tocsr()
        return hstack([self.word.transform(p), self.char.transform(p)]).tocsr()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfIntentClassifier":
        X = self._feats(texts, fit=True)
        self.clf.fit(X, list(labels))
        self.classes_ = [str(c) for c in self.clf.classes_]
        self._fitted = True
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise ModelNotTrainedError("TfidfIntentClassifier is not fitted")
        return self.clf.predict_proba(self._feats(texts))

    def predict(self, texts: Sequence[str]) -> list[str]:
        P = self.predict_proba(texts)
        return [self.classes_[i] for i in P.argmax(1)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "TfidfIntentClassifier":
        path = Path(path)
        if not path.exists():
            raise ModelNotTrainedError(f"Model file not found: {path}. Run scripts/train_baseline.py first.")
        return joblib.load(path)


class SentenceEncoder:
    """Multilingual sentence embedding interface (sentence-transformers). Lazy-loaded; needs model download."""

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover
                raise ImportError("pip install sentence-transformers torch") from e
            log.info("Loading encoder %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        m = self._load()
        return np.asarray(m.encode([normalize_for_model(t) for t in texts], batch_size=batch_size,
                                   normalize_embeddings=True, show_progress_bar=False))


class EmbeddingIntentClassifier:
    """Frozen multilingual encoder + Logistic Regression head."""

    def __init__(self, encoder: SentenceEncoder, C: float = 10.0, seed: int = 42):
        self.encoder = encoder
        self.name = f"embed_logreg[{encoder.model_name.split('/')[-1]}]"
        self.clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed)
        self.classes_: list[str] = []
        self._fitted = False

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "EmbeddingIntentClassifier":
        self.clf.fit(self.encoder.encode(texts), list(labels))
        self.classes_ = [str(c) for c in self.clf.classes_]
        self._fitted = True
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise ModelNotTrainedError("EmbeddingIntentClassifier is not fitted")
        return self.clf.predict_proba(self.encoder.encode(texts))

    def predict(self, texts: Sequence[str]) -> list[str]:
        return [self.classes_[i] for i in self.predict_proba(texts).argmax(1)]

    def save(self, path: Path) -> None:
        """Saves only the LR head + encoder name (encoder weights come from the HF cache)."""
        joblib.dump({"encoder": self.encoder.model_name, "clf": self.clf, "classes": self.classes_}, path)

    @staticmethod
    def load(path: Path) -> "EmbeddingIntentClassifier":
        d = joblib.load(path)
        m = EmbeddingIntentClassifier(SentenceEncoder(d["encoder"]))
        m.clf, m.classes_, m._fitted = d["clf"], d["classes"], True
        return m


class ZeroShotEmbeddingClassifier:
    """No-training pretrained-transformer inference: cosine similarity to label descriptions."""

    LABEL_DESCRIPTIONS = {
        "legal_question": "A question about what the law says, rights, penalties or legal validity.",
        "document_request": "A request to draft or provide a legal template, form, letter or contract.",
        "procedure_info": "A question about the steps, documents or timing of an administrative or court procedure.",
        "complaint": "A complaint or grievance about an employer, neighbour, seller or administration.",
        "small_talk": "A greeting, thanks, goodbye or question about the assistant.",
        "out_of_scope": "A non-legal question about cooking, sport, technology, weather or entertainment.",
    }

    def __init__(self, encoder: SentenceEncoder, temperature: float = 0.05):
        self.encoder = encoder
        self.name = f"zeroshot[{encoder.model_name.split('/')[-1]}]"
        self.classes_ = list(self.LABEL_DESCRIPTIONS)
        self.temperature = temperature
        self._label_emb: np.ndarray | None = None

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if self._label_emb is None:
            self._label_emb = self.encoder.encode(list(self.LABEL_DESCRIPTIONS.values()))
        sims = self.encoder.encode(texts) @ self._label_emb.T / self.temperature
        sims -= sims.max(1, keepdims=True)
        e = np.exp(sims)
        return e / e.sum(1, keepdims=True)

    def predict(self, texts: Sequence[str]) -> list[str]:
        return [self.classes_[i] for i in self.predict_proba(texts).argmax(1)]


class HFGenerator:
    """Pretrained causal-LM inference interface (base or LoRA-merged/adapter model). Lazy; CPU-capable for small models."""

    def __init__(self, model_name: str, adapter_path: str | None = None, device: str | None = None,
                 max_new_tokens: int = 256):
        self.model_name, self.adapter_path, self.device = model_name, adapter_path, device
        self.max_new_tokens = max_new_tokens
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
            if self.adapter_path:
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
            self._model.eval()
            self.device = dev
        return self._tok, self._model

    def generate(self, prompt: str) -> str:
        import torch
        tok, model = self._load()
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
