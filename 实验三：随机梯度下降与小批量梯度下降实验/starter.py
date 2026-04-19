import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class SGDReg:
    def __init__(self, lr=0.01, epochs=200):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.loss_history = []

    def fit(self, X, y):
        # TODO: 实现随机梯度下降
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

class MiniBatchGDReg:
    def __init__(self, lr=0.01, epochs=200, batch_size=32):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.w = None
        self.loss_history = []

    def fit(self, X, y):
        # TODO: 实现小批量梯度下降
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 读取 airfoil_self_noise.dat，划分数据，比较两种算法
    pass
