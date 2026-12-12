# 实验五：Logistic回归实验

**两种错误的代价不同，阈值还选 0.5 吗？**

用马疝病数据模拟一项记录复核任务。把 0 错判成 1 扣 3 分，把 1 错判成 0 扣 1 分。你能只改变 Logistic 回归的判定阈值，减少总扣分吗？

[完整作业要求](assignment.md) · [打开 Notebook](LogisticRegression.ipynb) · [起步代码](starter.py) · [数据说明](数据说明.md)

## 本次必做

- 任务一｜检查数据和概率
- 任务二｜训练一次，比较九个阈值
- 任务三｜检验阈值能否迁移

预计 3–4 小时，包含实现与报告。主要工作为9 个阈值，2 种错误，1 次测试。选做题见完整题面末尾。

## 开始与提交

在本目录运行 `python starter.py` 检查数据。按题面补全函数后运行 `python ../tools/check_work.py 5`。实验记录放在 Notebook 或[报告模板](report_template.md)中，提交前核对[本次清单](submission_checklist.md)。

[返回课程目录](../README.md) · [环境配置](../docs/快速开始.md)
