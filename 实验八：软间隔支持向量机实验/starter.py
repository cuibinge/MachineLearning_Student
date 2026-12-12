"""实验八。直接运行只检查训练文件与分组划分。"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GroupShuffleSplit, train_test_split


HERE = Path(__file__).resolve().parent


def _read_mail(filename, x_key, y_key, n):
    data = loadmat(HERE / filename)
    X = np.asarray(data[x_key], dtype=float)
    y = data[y_key].ravel()
    if X.shape != (n, 1899) or y.shape != (n,):
        raise ValueError(f"{filename} 维度异常，得到 {X.shape} 与 {y.shape}。")
    if not np.all((X == 0) | (X == 1)) or set(y) != {0, 1}:
        raise ValueError(f"{filename} 的特征和原始标签都应为二值。")
    return X, np.where(y == 1, 1, -1)


def _row_keys(X):
    """把每行 0/1 压缩成字节串，便于比较完全相同的向量。"""
    return [row.tobytes() for row in np.packbits(X.astype(np.uint8), axis=1)]


def unseen_mask(X_train, X_other):
    """返回布尔数组，True 表示该行从未在 X_train 出现。"""
    seen = set(_row_keys(X_train))
    return np.array([key not in seen for key in _row_keys(X_other)], dtype=bool)


def load_mail():
    """仅划分训练文件。返回 X_train, X_val, y_train, y_val。"""
    X, y = _read_mail("spamTrain.mat", "X", "y", 4000)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, val = next(splitter.split(X, y, groups=_row_keys(X)))
    return X[train], X[val], y[train], y[val]


def load_mail_test():
    """选定模型后再读取官方测试文件。"""
    return _read_mail("spamTest.mat", "Xtest", "ytest", 1000)


def small_sample(X_train, y_train):
    """在训练子集中分层抽取 80 行，供两种求解器共用。"""
    rows, _ = train_test_split(
        np.arange(len(y_train)), train_size=80, stratify=y_train, random_state=42
    )
    return X_train[rows], y_train[rows]


class SoftSVM:
    def __init__(self, C=1.0, max_passes=20):
        self.C = C
        self.max_passes = max_passes
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        # TODO: 手写线性 SMO。检查成对更新范围与本题平均损失的关系。
        # 只在小样本上运行此求解器。最终保存 self.w、self.b，返回 self。
        raise NotImplementedError

    def objective(self, X, y):
        # TODO: 计算题面中的 J，供两种方法共用。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 返回一维的 −1 或 +1，注意得分为 0 的情形。
        raise NotImplementedError


class SoftSVMGD(SoftSVM):
    def __init__(self, C=1.0, lr=0.01, epochs=200):
        super().__init__(C=C)
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        # TODO: 零初始化。按题面步长同步更新权重和截距，返回 self。
        # 可用向量化运算，避免构造 n × n 的矩阵。
        raise NotImplementedError


if __name__ == "__main__":
    X_train, X_val, y_train, y_val = load_mail()
    print("训练", X_train.shape, y_train.shape, "验证", X_val.shape, y_val.shape)
    if not unseen_mask(X_train, X_val).all():
        raise ValueError("训练和验证中出现了相同向量。")
    print("分组检查通过。请先在 80 行小样本上对照求解器。")
