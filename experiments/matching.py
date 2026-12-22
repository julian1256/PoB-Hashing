from itertools import combinations

import torch
"""
根据形状为(127, 12, dim)的二进制保护模板数据, 计算真匹配、假匹配的Jaccard-XNOR相似度分数, 为后续的性能、安全性评估提供相似度数据。 
"""

def perform_match(tensor: torch.Tensor,similarity_func=None) -> dict:
    """
    Return genuine and imposter Jaccard-XNOR scores for a [identity, sample, dim] binary tensor. 
    Genuine scores compare every pair of samples within each identity. Imposter scores compare the first sample of each identity against every other identity's first sample.
    
    args:
        tensor (torch.Tensor): A binary tensor of shape [num_identities, num_samples, dim].
    
    returns:
        dict: {
            "genuine": torch.Tensor of shape [num_genuine_pairs],
            "imposter": torch.Tensor of shape [num_imposter_pairs]
        }

    """

    # 必须指定相似度函数
    assert similarity_func is not None, "Please provide a similarity function."
    # 真匹配，127个身份，每个身份有12个样本，两两配对。
    genuine = []
    for identity in tensor:
        for i, j in combinations(range(identity.shape[0]), 2):
            genuine.append(similarity_func(identity[i], identity[j]))

    # 假匹配，127个身份，都选第一个样本，两两配对。
    first_samples = tensor[:, 0, :]
    imposter = []
    for i, j in combinations(range(first_samples.shape[0]), 2):
        imposter.append(similarity_func(first_samples[i], first_samples[j]))

    return {
        "genuine": torch.tensor(genuine),
        "imposter": torch.tensor(imposter),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute pairwise genuine/impostor scores on a (N_id, N_sample, D) .pt tensor.")
    parser.add_argument("--data-path", type=str, required=True, help="Path to a .pt feature tensor of shape (N_id, N_sample, D).")
    args = parser.parse_args()

    data = (torch.load(args.data_path, map_location="cpu", weights_only=True).float() > 0).to(torch.uint8)
    scores = perform_match(data, similarity_func=lambda a, b: float((a == b).float().mean().item()))

    print(f"tensor shape: {tuple(data.shape)}")
    print(f"genuine pairs: {scores['genuine'].numel()}, mean {scores['genuine'].mean().item():.4f}")
    print(f"imposter pairs: {scores['imposter'].numel()}, mean {scores['imposter'].mean().item():.4f}")
