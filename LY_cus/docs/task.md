# 任务安排

> ~~由于实验思路错误，已经废弃本条目。~~

## 前言：

已经测试多种方法的准确率。
今天，通过测试，发现 PPLCNet 准确率与先进的网络差别不大。因此，构建各种形式的数据集，对其进行全面测试。
因此，构建各种形式的数据集，对其进行全面测试。

### 1. 构建数据集

一开始，在 UPAR challenge 中查看数据及相关信息，发现信息不全，缺乏 PARv2 数据集相关信息。
因此，从头来过！！！

~~错误的从 UPAR challenge 中下载数据集，发现数据集中没有 PARv2 数据集。~~

训练数据集:

```bash
Market1501
/home/musk/project/code/Paddle_attribute/upar_challenge/data/phase1/train/train_0.csv

PA100k
/home/musk/project/code/Paddle_attribute/upar_challenge/data/phase1/train/train_1.csv

PETA
/home/musk/project/code/Paddle_attribute/upar_challenge/data/phase1/train/train_2.csv

Market1501，PA100k 和 PETA
/home/musk/project/code/Paddle_attribute/upar_challenge/data/test_phase/val_track1/groundtruth.csv
```

修正后，从 UPAR dataset 中下载数据集，发现数据集中有 PARv2 数据集。

其提供了一整个 `pkl` 文件，包含了论文中所有实验信息。
但是，其封装的数据集，不符合 Paddle 和 strong baseline 的数据集格式，因此，需要进行转换。

```bash
/home/musk/project/code/Paddle_attribute/upar_dataset/UPAR/dataset_all.pkl
```

[1] SPECKER A, CORMIER M, BEYERER J. UPAR: Unified Pedestrian Attribute Recognition and Person Retrieval[M/OL]. arXiv, 2022[2023-06-28]. http://arxiv.org/abs/2209.02522. DOI:10.48550/arXiv.2209.02522.
[2] CORMIER M, SPECKER A, JACQUES J C S, et al. UPAR Challenge: Pedestrian Attribute Recognition and Attribute-based Person Retrieval - Dataset, Design, and Results[C/OL]//2023 IEEE/CVF Winter Conference on Applications of Computer Vision Workshops (WACVW). 2023: 166-175. DOI:10.1109/WACVW58289.2023.00022.

1.1 pkl 格式数据集
参照代码：
1.2 paddle 格式数据集

## 2. 测试 paddle 中多种方法

2.1 交叉测试多种方法在多个数据集上的效果
2.2 获得相应的结果，进一步分析 UPAR 论文实验
2.3 对比相关 sota 方法
