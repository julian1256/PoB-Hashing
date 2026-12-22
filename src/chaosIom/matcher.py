import numpy as np


def calculate_template_similarity(template1: np.ndarray, template2: np.ndarray) -> float:
    """Return IoM template similarity as index-wise match rate."""
    if len(template1) != len(template2):
        raise ValueError(f"Template lengths do not match: {len(template1)} != {len(template2)}")
    matches = np.sum(template1 == template2)
    return matches / len(template1)

