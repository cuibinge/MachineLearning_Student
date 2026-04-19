import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def one_hot(y, n_classes):
    # TODO
    raise NotImplementedError

class SoftmaxRegressor:
    def __init__(self, lr=0.05, epochs=300):
        self.lr = lr
        self.epochs = epochs
        self.W = None

    def fit(self, X, y):
        # TODO: 实现 Softmax 回归训练
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 读取 data.csv，进行多分类训练与评估
    pass
