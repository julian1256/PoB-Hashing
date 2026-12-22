from scipy.linalg import hadamard
import numpy as np 
from numpy .typing import NDArray
from scipy.ndimage import label


def hadamard_matrix(n=1024, normalize=False, dtype=np.float32):
    """Return a Hadamard matrix for modules that use the legacy API."""
    matrix = hadamard(n).astype(dtype)
    if normalize:
        matrix = matrix / np.sqrt(n)
    return matrix

def walsh(m=512) -> NDArray:
    """Generate an m x m Walsh matrix."""
    
    def gen_gray_code(N:int)->NDArray:
        """Generate N-bit Gray code."""
        sub_gray = np.array([[0], [1]])
        for n in range(2, N + 1):
            top_gray: NDArray = np.hstack((np.zeros((2**(n-1), 1)), sub_gray))
            bottom_gray:NDArray = np.hstack((np.ones((2**(n-1), 1)), sub_gray[::-1]))
            sub_gray:NDArray = np.vstack((top_gray, bottom_gray))
        return sub_gray
    
    N = int(np.log2(m))
    x = hadamard(m)  # 使用 scipy.linalg.hadamard 生成 Hadamard 矩阵
    walsh_matrix = np.zeros((m, m), dtype=int)
    graycode = gen_gray_code(N)
    nh1 = np.zeros((m, N), dtype=int)
    for i in range(m):
        q = graycode[i, :]
        nh = 0
        for j in range(N, 0, -1):
            nh1[i, j-1] = q[j-1] * 2**(j-1)
        nh = np.sum(nh1[i, :])
        walsh_matrix[i, :] = x[nh, :]
    return walsh_matrix

def cake_cutting(order=1024, partial=512, seed=42) -> NDArray:
    """Generate a cake-cutting matrix."""
    assert order & (order - 1) == 0, "order must be a power of 2"
    x = hadamard(order)

    piece_counts = np.zeros(order, dtype=int)
    # 利用scipy.ndimage.label计算连通区域
    structure = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0]
    ], dtype=int)
    # 计算每份cake的连通区域数量
    side = int(np.sqrt(order))
    assert side * side == order, "order must be a perfect square, e.g. 256, 1024, 4096"
    for i in range(order):
        A = x[i].reshape((side, side))
        _, num_pos = label(A == 1, structure=structure)
        _, num_neg = label(A == -1, structure=structure)
        piece_counts[i] = num_pos + num_neg
    seq = np.argsort(piece_counts,kind='stable') # 索引，按照piece_counts排升序
    cake_cutting_matrix = x[seq]
    rng = np.random.default_rng(seed)
    col_idex = rng.choice(order,size=partial,replace=False)

    return cake_cutting_matrix[:, col_idex] # zhang是 1x2m的特征 右乘 2m x M的矩

def gaussian_matrix(order: int = 1024, seed: int = 42) -> NDArray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 1.0, size=(order, order))
    return (matrix / np.sqrt(order)).astype(np.float32)

def haar_matrix(order: int = 1024, seed: int = 42) -> NDArray:
    rng = np.random.default_rng(seed)
    gaussian = rng.normal(0.0, 1.0, size=(order, order))

    q, r = np.linalg.qr(gaussian)

    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q @ np.diag(signs)

    return q.astype(np.float32)

def haar_matrix(order: int, seed: int = 42) -> np.ndarray:
    """Generate a Haar-distributed orthogonal order x order matrix."""
    if order <= 0:
        raise ValueError("order must be positive")

    rng = np.random.default_rng(seed)

    # A Gaussian square matrix
    matrix = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(order, order),
    )

    # QR decomposition
    q, r = np.linalg.qr(matrix)

    # Correct signs so that Q is a uniform Haar sample
    diagonal = np.diag(r)
    signs = np.where(diagonal >= 0.0, 1.0, -1.0)
    q = q @ np.diag(signs)

    return q.astype(np.float32)

def tv_ordered_hadamard(order=1024):

    side = int(np.sqrt(order))
    if side * side != order:
        raise ValueError("Hadamard dimension must be a square number for TV mask reshaping")

    H = hadamard(order).astype(np.int8)  # 1024 x 1024, values in {-1, +1}

    masks = H.reshape(order, side, side).astype(np.int16)

    dx = np.zeros_like(masks, dtype=np.int16)
    dy = np.zeros_like(masks, dtype=np.int16)

    dx[:, :, :-1] = masks[:, :, 1:] - masks[:, :, :-1]
    dy[:, :-1, :] = masks[:, 1:, :] - masks[:, :-1, :]

    tv = np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2).sum(axis=(1, 2))
    orderr = np.argsort(tv, kind="stable")
    return H[orderr]


# Backward-compatible name used by the face evaluation scripts.
def tv_hadamard_transform(order=1024):
    return tv_ordered_hadamard(order)
