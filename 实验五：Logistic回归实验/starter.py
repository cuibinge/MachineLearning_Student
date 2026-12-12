"""实验五。直接运行检查划分，完成 TODO 后在 Notebook 或脚本中调用。"""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
SEED = 42


def _read(filename, n_rows):
    data = np.loadtxt(DATA_DIR / filename)
    if data.shape != (n_rows, 22) or not np.isfinite(data).all():
        raise ValueError(f"{filename} 应有 {n_rows} 行、22 列，且没有非有限值")
    if not np.isin(data[:, -1], [0, 1]).all():
        raise ValueError(f"{filename} 的末列应为二分类标签 0 或 1")
    return data[:, :-1], data[:, -1].astype(int)


def load_data():
    """依次返回训练、验证、测试三组 (X, y)，尚未标准化，也未添加截距。"""
    X, y = _read("horseColicTraining.txt", 299)
    X_test, y_test = _read("horseColicTest.txt", 67)

    # 仅用原始特征排查跨文件重复，不使用测试标签筛选记录。
    test_keys = set(map(tuple, X_test))
    keep = [tuple(row) not in test_keys for row in X]
    X, y = X[keep], y[keep]

    # 相同特征可能对应不同标签。整组划分，避免同一特征向量跨集合出现。
    keys, groups = np.unique(X, axis=0, return_inverse=True)
    shuffled = np.random.default_rng(SEED).permutation(len(keys))
    n_val = int(np.ceil(0.2 * len(keys)))
    is_val = np.isin(groups.ravel(), shuffled[:n_val])
    return (X[~is_val], y[~is_val]), (X[is_val], y[is_val]), (X_test, y_test)


def sigmoid(z):
    """标量或数组输入，输出形状与输入一致。"""
    # TODO: 检查很大的正负数，避免 exp 溢出。
    raise NotImplementedError


def stoc_grad_ascent(X, y, alpha=0.01, n_iter=150, seed=SEED):
    """X 已含截距列，y 为一维数组。返回形状为 (X.shape[1],) 的权重。"""
    # TODO: 每轮生成新的随机排列，按样本更新权重。
    raise NotImplementedError


def predict(X, w, threshold=0.5):
    """X 已含截距列。返回形状为 (len(X),) 的 0/1 预测标签。"""
    # TODO: 计算正类概率，按题目规定处理等于阈值的情况。
    raise NotImplementedError


if __name__ == "__main__":
    train, val, test = load_data()
    for name, (X, y) in zip(("训练", "验证", "测试"), (train, val, test)):
        print(f"{name}集  X {X.shape}  y {y.shape}")
    print("数据读取完成。请先做任务一，再补全训练与评估流程。")
