"""实验二。直接使用本目录的 California Housing 数据。"""

from pathlib import Path

import numpy as np


def load_data():
    """返回未经缩放的 X (20640, 8) 与 y (20640,)。"""
    path = Path(__file__).resolve().with_name("california_housing.csv")
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    if table.shape != (20640, 9) or not np.isfinite(table).all():
        raise ValueError("请检查本地 California Housing 数据的形状和数值。")
    return table[:, :-1], table[:, -1]


class LassoSGD:
    """本题使用全批次次梯度法，X 已按训练集统计量标准化。"""

    def __init__(self, lam=0.01, lr=0.02, epochs=1500):
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None
        self.objective_history = []

    def fit(self, X, y):
        # TODO: 初始化权重和截距，逐轮更新并记录含惩罚项的训练目标，返回 self。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 输出形状为 (len(X),) 的预测值。
        raise NotImplementedError


class RidgeClosedForm:
    def __init__(self, lam=0.01):
        self.lam = lam
        self.w = None
        self.b = None

    def fit(self, X, y):
        # TODO: 按题面损失的归一化方式构造方程组，求解后返回 self。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 输出形状为 (len(X),) 的预测值。
        raise NotImplementedError


if __name__ == "__main__":
    X, y = load_data()
    print("California Housing", X.shape, y.shape)
    print("请按题面完成划分，再创建两组特征。")
