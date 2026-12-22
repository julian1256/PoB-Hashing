from pathlib import Path

import numpy as np

from .sliding_window import SlidingWindowMechanism


class ChaosBasedProtection:
    """Chaos-based cancellable template generation for fixed-length feature vectors."""

    def __init__(
        self,
        dimension: int,
        window_size: int = 3,
        initial_conditions=(0.98, 0.21, 0.46),
        sequence_length: int = 10000,
        generate_chaos_first: bool = False,
        sequence_cache_path: str = "./sequence.npy",
    ):
        if dimension <= 1:
            raise ValueError("dimension must be > 1.")
        if sequence_length < dimension:
            raise ValueError(
                f"sequence_length ({sequence_length}) must be >= dimension ({dimension})."
            )

        self.dimension = dimension
        self.sequence_length = sequence_length
        self.dt = 0.001
        self.u0, self.v0, self.w0 = initial_conditions
        self.sequence_cache_path = Path(sequence_cache_path)
        self.sliding_window = SlidingWindowMechanism(window_size)

        # Memristor parameters from the original scheme.
        self.R_off = 20e3
        self.R_on = 1e2
        self.M0 = 16e3
        self.u_v = 1e-14
        self.D = 1e-8
        self.beta = ((self.R_on - self.R_off) * self.u_v * self.R_on) / self.D**2
        self.N_3 = -((self.R_off - self.M0) ** 2) / (2 * self.beta)
        self.N_4 = -((self.R_on - self.M0) ** 2) / (2 * self.beta)
        self.N_5 = (self.R_off**2 - self.M0**2) / (2 * self.beta)
        self.N_6 = (self.R_on**2 - self.M0**2) / (2 * self.beta)

        self.a = 35.0
        self.b = 3.0
        self.c = 20.0
        self.alpha = 2000.0

        self.x_I, self.y_I, self.z_I = self._load_or_generate_sequences(generate_chaos_first)
        self.Pi_n = self._find_dimension_indices(self.x_I)
        self.C_s = self._generate_chaos_seed(self.Pi_n, seed_index=1)

    def _load_or_generate_sequences(self, generate_chaos_first: bool):
        if not generate_chaos_first and self.sequence_cache_path.exists():
            data = np.load(self.sequence_cache_path, allow_pickle=True).item()
            return data["u"], data["v"], data["w"]

        u, v, w = self._generate_chaos_sequences(self.sequence_length)
        np.save(self.sequence_cache_path, {"u": u, "v": v, "w": w})
        return u, v, w

    def _reset_C_s(self, seed_index=1):
        return self._generate_chaos_seed(self.Pi_n, seed_index=seed_index)

    def _memristor_nonlinear_function(self, epsilon):
        if epsilon < self.N_5:
            return (epsilon - self.N_3) / self.R_off
        if self.N_5 <= epsilon <= self.N_6:
            return (np.sqrt(2 * self.beta * epsilon + self.M0**2) - self.M0) / self.beta
        if self.N_6 < epsilon:
            return (epsilon - self.N_4) / self.R_on
        raise ValueError("Invalid epsilon in memristor nonlinear function.")

    def _memristor_chaotic_map(self, last_u, last_v, last_w):
        u_dot = self.a * (last_v - last_u)
        h = self._memristor_nonlinear_function(-np.abs(last_u))
        v_dot = (self.c - self.a) * self.alpha * h - last_u * last_w + self.c * last_v
        w_dot = last_u * last_v - self.b * last_w
        return u_dot, v_dot, w_dot

    def _generate_chaos_sequences(self, length):
        u_seq = np.zeros(length)
        v_seq = np.zeros(length)
        w_seq = np.zeros(length)

        u_seq[0] = self.u0
        v_seq[0] = self.v0
        w_seq[0] = self.w0

        for i in range(1, length):
            u_dot, v_dot, w_dot = self._memristor_chaotic_map(
                u_seq[i - 1], v_seq[i - 1], w_seq[i - 1]
            )
            u_seq[i] = u_seq[i - 1] + u_dot * self.dt
            v_seq[i] = v_seq[i - 1] + v_dot * self.dt
            w_seq[i] = w_seq[i - 1] + w_dot * self.dt

        x_I = np.floor(((u_seq + v_seq + 100) % 1) * 10**16) % (self.dimension + 1)
        y_I = np.floor(((u_seq + w_seq + 100) % 1) * 10**16) % (self.dimension + 1)
        z_I = np.floor(((v_seq + w_seq + 100) % 1) * 10**16) % (self.dimension + 1)
        return x_I.astype(int), y_I.astype(int), z_I.astype(int)

    def _find_dimension_indices(self, x_I):
        return np.where(x_I == self.dimension)[0]

    def _generate_chaos_seed(self, pi_n: np.ndarray, seed_index=1):
        if seed_index <= 0:
            raise ValueError("seed_index must be >= 1.")
        start = 7000 * (seed_index - 1)
        end = 7000 * seed_index
        span = pi_n[start:end]
        if len(span) == 0:
            raise ValueError(
                "No sequence span available for this seed_index; increase sequence_length."
            )
        rng = np.random.default_rng(seed=span)
        return rng.permutation(np.arange(0, self.dimension))

    def process_shuffle_indices(self, y_I: np.ndarray):
        result = np.zeros(self.dimension, dtype=np.int64)
        mask = y_I != 0
        unique_indices = np.unique(y_I[mask], return_index=True)[1]
        unique_count = len(unique_indices)

        result[:unique_count] = y_I[np.sort(unique_indices)]
        existing_values = set(result[:unique_count])
        missing_values = np.array(
            [x for x in range(1, self.dimension + 1) if x not in existing_values],
            dtype=np.int64,
        )

        remaining_space = self.dimension - unique_count
        result[unique_count:] = missing_values[:remaining_space]
        return result

    def _generate_facecode(self, feature_vector: np.ndarray, seed_index=1):
        if len(feature_vector) != self.dimension:
            raise ValueError(
                f"Feature dimension ({len(feature_vector)}) does not match {self.dimension}."
            )

        y_I = self.y_I[7000 * (seed_index - 1) : 7000 * seed_index]
        if len(y_I) == 0:
            raise ValueError(
                "No y_I span available for this seed_index; increase sequence_length."
            )

        processed_y_I = self.process_shuffle_indices(y_I)
        idx = np.arange(0, self.dimension)[: self.dimension // 2]
        shuffled_indices = np.subtract(processed_y_I, 1)

        # Keep behavior aligned with the original repository implementation:
        # the swap is applied on a working array, but the method returns the
        # copied pre-swap vector.
        working = np.copy(feature_vector)
        t = working[shuffled_indices[idx]]
        working[shuffled_indices[idx]] = working[shuffled_indices[self.dimension - idx - 1]]
        working[shuffled_indices[self.dimension - idx - 1]] = t
        return np.copy(feature_vector)

    def protect_feature(self, feature_vector: np.ndarray, seed_index=1, iom_type="min"):
        facecode = self._generate_facecode(feature_vector, seed_index=seed_index)
        self.C_s = self._reset_C_s(seed_index=seed_index)
        protected_template = self.sliding_window.process_feature(
            facecode, self.C_s, iom_type=iom_type
        )
        return facecode, self.C_s, protected_template
