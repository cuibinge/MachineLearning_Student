import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class LassoSGD:
    def __init__(self, lam=0.1, lr=0.01, epochs=500):
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.w = None

    def fit(self, X, y):
        # TODO: 实现带 L1 正则项的次梯度下降
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

class RidgeClosedForm:
    def __init__(self, lam=1.0):
        self.lam = lam
        self.w = None

    def fit(self, X, y):
        # TODO: 实现岭回归闭式解
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 获取数据、标准化、建模、评价
    pass
