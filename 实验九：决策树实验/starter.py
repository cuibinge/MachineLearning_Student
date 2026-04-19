import numpy as np
import pandas as pd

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

    def fit(self, X, y):
        # TODO: 递归建树
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError

if __name__ == "__main__":
    # TODO: 用 bike.csv 做回归，用 voice.csv 做分类
    pass
