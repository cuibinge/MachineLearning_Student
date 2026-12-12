# 实验四：牛顿迭代与坐标下降实验

**从光滑曲线到带尖点的目标，怎样更新参数？**

一位同学想沿用求极小值的牛顿法来训练 Lasso。遇到某个系数恰好为零时，这个方案会遇到什么困难？

[完整作业要求](assignment.md) · [打开 Notebook](Newton.ipynb) · [起步代码](starter.py) · [数据说明](数据说明.md)

## 本次必做

- 任务一｜分清求根与求极小值
- 任务二｜把一次更新限制在一个坐标
- 任务三｜用车辆数据核验算法

预计 2 小时，包含实现与报告。主要工作为两种牛顿更新，逐坐标求解与核验。选做题见完整题面末尾。

## 开始与提交

在本目录运行 `python starter.py` 检查数据。按题面补全函数后运行 `python ../tools/check_work.py 4`。实验记录放在 Notebook 或[报告模板](report_template.md)中，提交前核对[本次清单](submission_checklist.md)。

[返回课程目录](../README.md) · [环境配置](../docs/快速开始.md)
