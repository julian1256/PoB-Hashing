import numpy as np


class SlidingWindowMechanism:
    """Sliding-window IoM encoder used by the chaos protection pipeline."""

    def __init__(self, window_size: int):
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        self.window_size = window_size

    def get_windows(self, feature_vector: np.ndarray):
        windows = []
        for i in range(len(feature_vector) - self.window_size + 1):
            windows.append(feature_vector[i : i + self.window_size])
        return windows

    @staticmethod
    def find_min_indices(windows):
        return np.array([np.argmin(window) for window in windows])

    @staticmethod
    def find_max_indices(windows):
        return np.array([np.argmax(window) for window in windows])

    @staticmethod
    def calculate_matching(indices1: np.ndarray, indices2: np.ndarray):
        if len(indices1) != len(indices2):
            raise ValueError("Index lengths do not match.")
        return np.where(indices1 == indices2, 1, 0)

    def process_feature(self, feature_vector: np.ndarray, chaos_seed: np.ndarray, iom_type: str = "min"):
        # Original implementation uses 1-based indexing in sequence generation.
        chaos_seed = np.subtract(chaos_seed, 1)
        shuffled = feature_vector[chaos_seed]
        windows = self.get_windows(shuffled)

        if iom_type == "min":
            return self.find_min_indices(windows)
        if iom_type == "max":
            return self.find_max_indices(windows)
        raise ValueError("iom_type must be 'min' or 'max'.")

