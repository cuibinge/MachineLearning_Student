"""实验九。直接运行只读取数据并检查划分。"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


HERE = Path(__file__).resolve().parent


def _dataset(X, y, indices):
    names = list(X.columns)
    X, y = X.to_numpy(dtype=float), np.asarray(y)
    if y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("请检查标签长度以及特征、标签中的缺失值。")
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(y))):
        raise ValueError("训练、验证和测试索引必须互斥且覆盖全部数据。")
    train, val, test = [(X[idx], y[idx]) for idx in indices]
    return train, val, test, names


def load_bike_frame():
    """读取原始表，保留时间与计数字段以供核查。"""
    return pd.read_csv(HERE / "bike.csv", parse_dates=["datetime"])


def load_bike():
    """按年月划分。返回 (X_train, y_train), (X_val, y_val), (X_test, y_test), names。"""
    frame = load_bike_frame().sort_values("datetime").reset_index(drop=True)
    time = frame["datetime"].dt
    X = frame.drop(columns=["datetime", "casual", "registered", "count"])
    X["hour"] = time.hour
    if X.shape != (10886, 9):
        raise ValueError("请核对 bike.csv 的行数和字段。")
    train = time.year == 2011
    val = (time.year == 2012) & (time.month <= 6)
    test = (time.year == 2012) & (time.month > 6)
    indices = [np.flatnonzero(mask) for mask in (train, val, test)]
    return _dataset(X, frame["count"], indices)


def load_voice():
    """整行去重，分两步做分层抽样。返回格式同 load_bike。"""
    frame = pd.read_csv(HERE / "voice.csv")
    if frame.shape != (3168, 21) or set(frame["label"]) != {"male", "female"}:
        raise ValueError("请核对 voice.csv 的行列数和标签。")
    frame = frame.drop_duplicates().reset_index(drop=True)
    X = frame.drop(columns="label")
    y = (frame["label"] == "male").to_numpy(dtype=int)
    train, rest = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=42
    )
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=42)
    return _dataset(X, y, (train, val, test))


def candidate_thresholds(column):
    """当前节点的一列特征。相邻唯一值的中点多于 32 个时等距抽取 32 个。"""
    values = np.unique(column)
    mid = (values[:-1] + values[1:]) / 2
    if len(mid) > 32:
        mid = mid[np.linspace(0, len(mid) - 1, 32, dtype=int)]
    return mid


class Node:
    def __init__(self):
        self.j = None
        self.theta = None
        self.value = None
        self.left = None
        self.right = None


class CART:
    def __init__(self, max_depth=5, min_samples_split=2, task="regression"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.task = task
        self.root = None

    def impurity(self, y):
        # TODO: 根据 self.task 计算方差或信息熵。
        raise NotImplementedError

    def best_split(self, X, y):
        # TODO: 在当前节点逐列调用 candidate_thresholds，跳过空分支。
        # 约定分数相同时保留最先找到的分裂。
        raise NotImplementedError

    def build(self, X, y, depth):
        # TODO: 保存节点预测值，检查停止条件，再递归建树。返回 Node。
        raise NotImplementedError

    def fit(self, X, y):
        if self.task not in {"regression", "classification"}:
            raise ValueError("task 应为 regression 或 classification。")
        self.root = self.build(X, y, depth=0)
        return self

    def leaf_values(self, X):
        # TODO: 逐行走到叶子，返回均值或正类概率的一维数组。
        raise NotImplementedError

    def predict(self, X):
        # TODO: 根据任务，将 leaf_values 的结果转换为回归或分类预测。
        raise NotImplementedError


if __name__ == "__main__":
    for name, loader in (("bike", load_bike), ("voice", load_voice)):
        train, val, test, names = loader()
        print(name, "训练/验证/测试", train[0].shape, val[0].shape, test[0].shape)
        print("特征", names)
    print("数据检查通过。请先用四行样本检查 CART 的根分裂。")
