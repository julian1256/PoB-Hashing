# chaos_iom_theme

这是从当前仓库抽离出的“方案主题”核心模块，包含：

- 混沌序列生成（memristor-chaos）
- FaceCode 生成与可撤销模板保护
- 滑动窗口 IoM（`min` / `max`）
- 受保护模板相似度计算

## 文件结构

- `protection.py`：`ChaosBasedProtection` 主类
- `sliding_window.py`：`SlidingWindowMechanism`
- `matcher.py`：模板相似度函数
- `__init__.py`：统一导出接口

## 快速使用

```python
import numpy as np
from chaos_iom_theme import ChaosBasedProtection, calculate_template_similarity

dimension = 512
protection = ChaosBasedProtection(
    dimension=dimension,
    window_size=3,
    sequence_length=500000,
    generate_chaos_first=False,
    sequence_cache_path="./sequence.npy",
)

f1 = np.random.rand(dimension)
f2 = np.random.rand(dimension)

_, _, t1 = protection.protect_feature(f1, seed_index=1, iom_type="min")
_, _, t2 = protection.protect_feature(f2, seed_index=1, iom_type="min")
sim = calculate_template_similarity(t1, t2)
print("similarity:", sim)
```

## 依赖

- `numpy`

可选（仅你需要可视化或复现原仓库完整实验时）：

- `scipy`
- `tqdm`
- `matplotlib`

## 集成建议

把整个 `chaos_iom_theme` 文件夹复制到目标项目，确保目标项目 Python 路径可导入该目录即可。

