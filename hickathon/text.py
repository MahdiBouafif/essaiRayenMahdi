import os

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer


class TextVectorizer:

    def __init__(self, n_features: int = 2**20, n_jobs: int | None = None, chunk_size: int = 20_000):
        self.n_features = n_features
        self.n_jobs = n_jobs
        self.chunk_size = chunk_size
        self.tfidf = TfidfTransformer(sublinear_tf=True)

    def _hashers(self) -> tuple[HashingVectorizer, HashingVectorizer]:
        word = HashingVectorizer(ngram_range=(1, 2), n_features=self.n_features, alternate_sign=False, norm=None,
                                 lowercase=True, token_pattern=r"(?u)\b\w+\b|[!?…]", dtype=np.float32)
        char = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=self.n_features,
                                 alternate_sign=False, norm=None, lowercase=False, dtype=np.float32)
        return word, char

    def _counts(self, texts) -> sp.csr_matrix:
        texts = list(texts)
        word, char = self._hashers()

        def chunk(part):
            return sp.hstack([word.transform(part), char.transform(part)], format="csr")

        parts = [texts[i : i + self.chunk_size] for i in range(0, len(texts), self.chunk_size)]
        n_jobs = self.n_jobs or min(12, os.cpu_count() or 1)
        if len(parts) == 1 or n_jobs == 1:
            return chunk(texts)
        return sp.vstack(Parallel(n_jobs=n_jobs)(delayed(chunk)(p) for p in parts), format="csr")

    def fit(self, texts) -> "TextVectorizer":
        self.tfidf.fit(self._counts(texts))
        return self

    def transform(self, texts) -> sp.csr_matrix:
        if hasattr(self, "word"):
            return sp.hstack([self.word.transform(texts), self.char.transform(texts)], format="csr")
        return self.tfidf.transform(self._counts(texts)).astype(np.float32)

    def fit_transform(self, texts) -> sp.csr_matrix:
        counts = self._counts(texts)
        return self.tfidf.fit(counts).transform(counts).astype(np.float32)


class GpuRidge:

    def __init__(self, X: sp.csr_matrix, device: str = "cuda"):
        import warnings

        import torch

        warnings.filterwarnings("ignore", message="Sparse (CSR tensor support|invariant checks)")

        self.torch, self.device = torch, device
        X = X.astype(np.float32).tocsr()
        Xt = X.T.tocsr()
        self.n, self.p = X.shape
        self.X = self._to_gpu(X)
        self.Xt = self._to_gpu(Xt)

    def _to_gpu(self, M: sp.csr_matrix):
        t = self.torch
        index = np.int32 if M.nnz < 2**31 else np.int64
        return t.sparse_csr_tensor(t.from_numpy(M.indptr.astype(index)), t.from_numpy(M.indices.astype(index)),
                                   t.from_numpy(M.data), size=M.shape).to(self.device)

    def fit(self, y: np.ndarray, rows: np.ndarray | None = None, alpha: float = 2.0, tol: float = 1e-4,
            max_iter: int = 500) -> tuple[np.ndarray, np.ndarray]:
        t = self.torch
        mask = t.zeros(self.n, 1, device=self.device)
        mask[t.as_tensor(rows if rows is not None else np.arange(self.n), device=self.device)] = 1.0
        n_rows = mask.sum()
        Y = t.as_tensor(y, dtype=t.float32, device=self.device)
        y_mean = (Y * mask).sum(0) / n_rows
        mu = (self.Xt @ mask) / n_rows

        def xc(v):
            return (self.X @ v - mu.T @ v) * mask

        def xct(u):
            return self.Xt @ u - mu * u.sum(0, keepdim=True)

        b = xct((Y - y_mean) * mask)
        w = t.zeros_like(b)
        r = b.clone()
        p_dir = r.clone()
        rs = (r * r).sum(0)
        b_norm = b.norm(dim=0)
        for _ in range(max_iter):
            Ap = xct(xc(p_dir)) + alpha * p_dir
            step = rs / (p_dir * Ap).sum(0)
            w += step * p_dir
            r -= step * Ap
            rs_new = (r * r).sum(0)
            if bool((rs_new.sqrt() <= tol * b_norm).all()):
                break
            p_dir = r + (rs_new / rs) * p_dir
            rs = rs_new
        intercept = y_mean - (mu.T @ w).squeeze(0)
        return w.cpu().numpy(), intercept.cpu().numpy()

    def predict_rows(self, coef: np.ndarray, intercept: np.ndarray, rows: np.ndarray) -> np.ndarray:
        t = self.torch
        pred = self.X @ t.as_tensor(coef, device=self.device) + t.as_tensor(intercept, device=self.device)
        return pred[t.as_tensor(rows, device=self.device)].cpu().numpy()

    def free(self) -> None:
        del self.X, self.Xt
        self.torch.cuda.empty_cache()
