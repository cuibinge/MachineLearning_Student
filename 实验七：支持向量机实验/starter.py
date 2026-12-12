"""实验七。直接运行只核对数据，训练部分留给你完成。"""

import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _read_table(name, shape):
    table = np.loadtxt(Path(__file__).resolve().with_name(name), delimiter=",", skiprows=1)
    if table.shape != shape or set(table[:, -1]) != {0, 1, 2} or not np.isfinite(table).all():
        raise ValueError(f"请核对 {name} 的维度、特征与标签。")
    return table[:, :-1], table[:, -1].astype(int)


def _split(X, y):
    if X.shape != (len(y), 2) or set(y) != {-1, 1} or not np.isfinite(X).all():
        raise ValueError("应有两列数值特征和两种标签 −1、+1。")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def load_iris_data():
    """取花瓣长、宽。原标签 0 为正类，原标签 1 为负类。"""
    X, y = _read_table("iris.csv", (150, 5))
    keep = y < 2
    return _split(X[keep, 2:4], np.where(y[keep] == 0, 1, -1))


def load_wine_data():
    """取酒精、苹果酸含量。第二类为正类，其余为负类。"""
    X, y = _read_table("wine.csv", (178, 14))
    return _split(X[:, :2], np.where(y == 1, 1, -1))


class SVM:
    def __init__(self, C=1.0, max_passes=20):
        self.C = C
        self.max_passes = max_passes
        self.w = None
        self.b = 0.0

    def kernel_matrix(self, X, Z):
        """输入两批行向量，输出形状 (len(X), len(Z))。"""
        # TODO: 用线性核计算每对样本的相似度。
        raise NotImplementedError

    def bounds(self, i, j):
        # TODO: 按 self.y_ 中两标签的关系给出新 alpha[j] 的上下界 (L, H)。
        raise NotImplementedError

    def smo(self, K):
        # TODO: 用 self.alpha、self.y_、self.b 和 K 做成对更新。
        # 保留首次有效更新记录和实际扫描轮数。
        raise NotImplementedError

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y).reshape(-1)
        self.alpha = np.zeros(len(self.y_))
        self.b = 0.0
        self.smo(self.kernel_matrix(self.X_, self.X_))
        return self

    def linear_weights(self):
        # TODO: 仅在线性核情形还原权重向量。
        raise NotImplementedError

    def decision_function(self, X):
        # TODO: 用核展开计算分数。应返回一维数组，兼容两种核。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 将分数转成 −1 或 +1，约定分数为 0 时判正。
        raise NotImplementedError


class KernelSVM(SVM):
    def kernel_matrix(self, X, Z):
        # TODO: 实现高斯核，gamma 固定为 0.5，沿用父类 SMO。
        raise NotImplementedError


if __name__ == "__main__":
    for name, loader in (("Iris", load_iris_data), ("Wine", load_wine_data)):
        X_train, X_test, y_train, y_test = loader()
        print(name, "训练", X_train.shape, y_train.shape, "测试", X_test.shape, y_test.shape)
    print("数据检查通过。请先完成 SVM 的线性核与 SMO 更新。")
