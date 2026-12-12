"""实验六。直接运行检查数据，完成 TODO 后在 Notebook 或脚本中调用。"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
SEED = 42
CLASS_NAMES = tuple(f"Class_{i}" for i in range(1, 10))
FEATURES = [f"feat_{i}" for i in range(1, 94)]


def load_data():
    """返回原始数值特征和一维字符串标签。id 仅用于检查标识符。"""
    data = pd.read_csv(DATA_DIR / "data.csv")
    if data.shape != (61878, 95) or set(data.columns) != {"id", "target", *FEATURES}:
        raise ValueError("请核对 Otto 数据文件的行数和列名")
    if data["id"].isna().any() or not data["id"].is_unique:
        raise ValueError("商品编号有缺失或重复")
    X = data[FEATURES].to_numpy(dtype=float)
    labels = data["target"].to_numpy(dtype=str)
    if not np.isfinite(X).all() or set(labels) != set(CLASS_NAMES):
        raise ValueError("特征须为有限数，标签须覆盖 Class_1 至 Class_9")
    return X, labels


def one_hot(y, n_classes):
    """输入一维整数标签，返回形状为 (len(y), n_classes) 的矩阵。"""
    # TODO: 用同一编码规则处理完整数据和仅出现部分类别的小批次。
    raise NotImplementedError


def softmax(scores):
    """输入形状为 (样本数, 类别数) 的分数矩阵，输出同形状的概率矩阵。"""
    # TODO: 逐行归一化，检查大分数的数值稳定性。
    raise NotImplementedError


class SoftmaxRegressor:
    def __init__(self, lr=0.1, epochs=80):
        self.lr = lr
        self.epochs = epochs
        self.W = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        """X 为标准化特征，不含截距列。y 是一维整数标签。训练后返回 self。"""
        # TODO: 初始化参数和损失记录，按平均交叉熵的梯度更新 W、b。
        raise NotImplementedError

    def predict_proba(self, X):
        """返回各类概率，列顺序与 CLASS_NAMES 一致。"""
        # TODO: 根据线性分数计算概率。
        raise NotImplementedError

    def predict(self, X):
        """返回一维整数标签。"""
        # TODO: 每行选出一个预测类别。
        raise NotImplementedError


if __name__ == "__main__":
    X, labels = load_data()
    print(f"数据读取完成  X {X.shape}  labels {labels.shape}  {len(CLASS_NAMES)} 类")
    print("请从任务一的标签编码和分层划分开始，补全训练与评估流程。")
