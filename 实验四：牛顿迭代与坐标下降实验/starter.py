"""实验四起步代码。直接运行检查原始数据，保留缺失值。"""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "cylinders", "displacement", "horsepower",
    "weight", "acceleration", "model_year",
]


def load_data():
    """返回 X (398, 6) 和 y (398,)，列顺序见 FEATURES。"""
    path = Path(__file__).resolve().with_name("auto_mpg.csv")
    data = pd.read_csv(path)
    X = data[FEATURES].to_numpy(dtype=float)
    y = data["mpg"].to_numpy(dtype=float)
    if X.shape != (398, 6) or np.isinf(X).any() or not np.isfinite(y).all():
        raise ValueError(f"请检查 {path.name} 的行列数和数值")
    return X, y


def newton_demo(w0=-1.5, eps=1e-3, max_iter=20):
    """返回迭代记录 [(w, f, df), ...] 和停止原因。"""
    # TODO: 实现 f(w) = w² 的牛顿极小化，记录初值及更新后的状态。
    raise NotImplementedError


class CoordinateLasso:
    def __init__(self, lam=0.5, epochs=1000, tol=1e-6):
        self.lam = lam
        self.epochs = epochs
        self.tol = tol
        self.w = None
        self.b = None
        self.objective_history = []

    def soft_threshold(self, z, gamma):
        # TODO: 返回标量 z 经阈值 gamma 处理后的结果，注意两个边界。
        raise NotImplementedError

    def fit(self, X, y):
        # TODO: 输入是已填补、已标准化的训练特征与原单位的目标。
        # 初始化参数，逐坐标更新，每轮记录目标并检查停止条件，返回 self。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 输出形状为 (len(X),) 的预测值。
        raise NotImplementedError


if __name__ == "__main__":
    X, y = load_data()
    print("车辆数据自检通过", X.shape, y.shape)
    print("特征顺序", FEATURES)
    print("请先划分数据，再用训练集确定填补值与标准化参数。")
