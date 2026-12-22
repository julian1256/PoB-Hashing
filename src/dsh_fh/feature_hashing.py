from dataclasses import dataclass

import numpy as np


@dataclass
class EnrollmentTemplates:
    templates: np.ndarray
    encoded_keys: np.ndarray
    labels: np.ndarray


class FeatureHasher:
    def __init__(self, feature_dim: int = 512, code_length: int = 1024, q: int = 2, seed: int = 42):
        if feature_dim <= 0 or feature_dim & (feature_dim - 1):
            raise ValueError("feature_dim must be a positive power of two for FWHT")
        if code_length <= 0 or code_length % q != 0:
            raise ValueError("code_length must be positive and divisible by q")
        if q < 2 or q > feature_dim:
            raise ValueError("q must be in [2, feature_dim]")

        self.feature_dim = int(feature_dim)
        self.code_length = int(code_length)
        self.q = int(q)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        self.row_index_matrix = np.vstack(
            [rng.choice(feature_dim, size=q, replace=False) for _ in range(code_length // 2)]
        ).astype(np.int64)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            row_index_matrix=self.row_index_matrix,
            feature_dim=np.array(self.feature_dim),
            code_length=np.array(self.code_length),
            q=np.array(self.q),
            seed=np.array(self.seed),
        )

    @classmethod
    def load(cls, path: str) -> "FeatureHasher":
        data = np.load(path)
        obj = cls(
            feature_dim=int(data["feature_dim"]),
            code_length=int(data["code_length"]),
            q=int(data["q"]),
            seed=int(data["seed"]),
        )
        obj.row_index_matrix = data["row_index_matrix"].astype(np.int64, copy=False)
        return obj

    @staticmethod
    def fwht(features: np.ndarray) -> np.ndarray:
        out = np.asarray(features, dtype=np.float32).copy()
        if out.ndim == 1:
            out = out[None, :]
        n = out.shape[1]
        if n <= 0 or n & (n - 1):
            raise ValueError("FWHT input dimension must be a power of two")
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                x = out[:, i : i + h].copy()
                y = out[:, i + h : i + h * 2].copy()
                out[:, i : i + h] = x + y
                out[:, i + h : i + h * 2] = x - y
            h *= 2
        return out

    def permutation_seeds(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        transformed = self.fwht(features)
        sampled = transformed[:, self.row_index_matrix]
        min_pos = np.argmin(sampled, axis=2).astype(np.int64)
        max_pos = np.argmax(sampled, axis=2).astype(np.int64)
        seeds = np.empty((features.shape[0], self.code_length), dtype=np.int64)
        seeds[:, 0::2] = min_pos
        seeds[:, 1::2] = max_pos
        return seeds

    def generate_keys(self, n_templates: int, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return rng.integers(0, 2, size=(n_templates, self.code_length), dtype=np.uint8)

    def make_templates(self, keys: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.uint8)
        seeds = np.asarray(seeds, dtype=np.int64)
        if keys.shape != seeds.shape:
            raise ValueError(f"keys and seeds must have the same shape, got {keys.shape} and {seeds.shape}")
        key_blocks = keys.reshape(keys.shape[0], self.code_length // self.q, self.q)
        seed_blocks = seeds.reshape(seeds.shape[0], self.code_length // self.q, self.q)
        templates = np.take_along_axis(key_blocks, seed_blocks, axis=2)
        return templates.reshape(keys.shape).astype(np.uint8, copy=False)

    def enroll(
        self,
        features: np.ndarray,
        binary_codes: np.ndarray,
        labels: np.ndarray,
        key_seed: int,
    ) -> EnrollmentTemplates:
        seeds = self.permutation_seeds(features)
        keys = self.generate_keys(features.shape[0], seed=key_seed)
        templates = self.make_templates(keys, seeds)
        encoded_keys = np.bitwise_xor(keys, binary_codes.astype(np.uint8))
        return EnrollmentTemplates(
            templates=templates,
            encoded_keys=encoded_keys,
            labels=np.asarray(labels, dtype=np.int64),
        )

    def query_templates_for_enrollment(self, query_code: np.ndarray, query_seed: np.ndarray, encoded_keys: np.ndarray):
        query_code = np.asarray(query_code, dtype=np.uint8)
        decoded_keys = np.bitwise_xor(encoded_keys, query_code[None, :])
        repeated_seeds = np.broadcast_to(query_seed[None, :], decoded_keys.shape)
        return self.make_templates(decoded_keys, repeated_seeds)
