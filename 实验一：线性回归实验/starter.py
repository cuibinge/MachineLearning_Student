"""实验一。无需解压，运行此文件可检查原始数据。"""

import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


def load_price_data():
    """读取面积 X (7, 1) 和价格 y (7,)，行序与原表编号 1 到 7 一致。"""
    path = Path(__file__).resolve().with_name("linear_regression.tgz")
    with tarfile.open(path, "r:gz") as archive:
        with archive.extractfile("linear_regression/price_info.csv") as stream:
            data = pd.read_csv(stream)
    X = data[["square_feet"]].to_numpy(dtype=float)
    y = data["price"].to_numpy(dtype=float)
    if not np.array_equal(data["No"], np.arange(1, 8)) or not np.isfinite(data).all().all():
        raise ValueError("请检查压缩包内的编号、行数及数值。")
    return X, y


def fit_line(X, y):
    """X 为 (n, 1)，y 为 (n,)。返回两个标量 (斜率, 截距)。"""
    # TODO: 手写含截距最小二乘，处理所有面积相同的边界情况。
    raise NotImplementedError


def leave_one_out(X, y):
    """按原行序返回两组一维预测值与每轮的 (斜率, 截距) 数组，形状 (n, 2)。"""
    # TODO: 每次留出一个样本，在其余数据上重新拟合直线和均值基线。
    raise NotImplementedError


if __name__ == "__main__":
    X, y = load_price_data()
    print("样本与目标", X.shape, y.shape, "面积范围", X.min(), X.max())
    print("请先画出面积和房价的关系，再推导直线参数。")
