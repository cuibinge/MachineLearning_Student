"""实验三起步代码。直接运行检查原始数据。"""

from pathlib import Path

import numpy as np


def load_data():
    """返回未标准化的特征 X 和一维目标 y。"""
    path = Path(__file__).resolve().with_name("airfoil_self_noise.dat")
    data = np.loadtxt(path, delimiter="\t")
    if data.shape != (1503, 6) or not np.isfinite(data).all():
        raise ValueError(f"请检查 {path.name} 的行列数和数值")
    return data[:, :-1], data[:, -1]


class SGDReg:
    def __init__(self, lr=0.01, epochs=30, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w = None
        self.b = None
        self.loss_history = []    # 每轮结束后的全训练集 MSE
        self.update_history = []  # 每轮结束时的累计更新次数
        self.checkpoints = {}     # 更新次数 100, 200, ..., 1000 对应的全训练集 MSE
        self.samples_seen = 0     # 累计处理的训练样本数

    def fit(self, X, y):
        # TODO: 重置参数、记录与随机数生成器，逐样本更新，逐轮记录，返回 self。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 输出形状为 (len(X),) 的预测值。
        raise NotImplementedError


class MiniBatchGDReg(SGDReg):
    """沿用 SGDReg 的预测方法和记录格式。"""

    def __init__(self, lr=0.01, epochs=30, batch_size=32, seed=42):
        super().__init__(lr=lr, epochs=epochs, seed=seed)
        self.batch_size = batch_size

    def fit(self, X, y):
        # TODO: 按小批量更新，检查最后一批的大小，逐轮记录，返回 self。
        raise NotImplementedError


if __name__ == "__main__":
    X, y = load_data()
    print("机翼噪声数据自检通过", X.shape, y.shape)
    print("请先划分数据，再标准化特征。完成算法后先试 17 行自测。")
