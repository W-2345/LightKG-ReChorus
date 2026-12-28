# LightKG Reproduction on ReChorus 1.0

本仓库是课程论文复现项目：在 **ReChorus 1.0** 框架中实现 **LightKG
(KDD 2025)**，并在 ReChorus 提供的 `Grocery_and_Gourmet_Food` 与
`ml-1m` 两个数据集上，与 `KDA`、`SLRCPlus`、`CFKG` 进行统一协议对比。

小组编号：13  成员：李源尚、黄冠霖。

代码仓库：<https://github.com/W-2345/LightKG-ReChorus>

## 目录结构

```text
src/                         ReChorus 1.0 与新增 LightKG 模型
src/models/general/LightKG.py
experiments/                正式实验脚本、结果收集与绘图脚本
results/                    metrics.csv、汇总表和图片
report/                     课程复现报告
requirements.txt
README.md
```

本仓库不提交 ReChorus 数据文件和中间缓存。运行实验前，请从
[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus) 的
`ReChorus1.0` 分支获取 `data/Grocery_and_Gourmet_Food` 和
`data/ml-1m`，放入本项目根目录的 `data/` 对应目录。

## 测试环境

- Python 3.10.20
- PyTorch 2.12.0+cu126
- NumPy 1.23.5
- pandas 2.3.3
- SciPy 1.15.3
- 单张 NVIDIA GeForce RTX 4060 Laptop GPU

## LightKG 实现

核心文件为 `src/models/general/LightKG.py`，保留论文的三个关键设计：

1. 用标量关系嵌入代替稠密关系向量；
2. 在稀疏协同知识图谱上进行度数归一化线性传播，并对各层均值池化；
3. 使用 BPR 排序损失和基于原始用户—物品图的对比正则项。

ReChorus 的 `KGReader` 将商品关系和 ML-1M 题材属性统一保存在
`corpus.relation_df`。模型把用户—物品交互作为关系 0，与 KG 三元组及反向边
组成协同知识图谱。

为适配单卡与百万级交互，对比损失每个训练 batch 随机抽样最多 64 个用户和
物品，以稀疏—稠密矩阵乘法计算局部 `A`、`A²` 相似度，并按
`(batch_size / sample_size)²` 还原全 batch 求和的无偏量级。BPR 主损失、
传播结构和评测协议均不改变。

另外，`src/models/general/CFKG.py` 增加了训练期的虚拟 `item_id`，用于兼容
ReChorus 1.0 `BaseRunner` 对 `batch['item_id']` 的随机列重排逻辑；该补丁不
改变 CFKG 的预测公式。

## 运行 LightKG

以下命令均在 `src/` 目录运行：

```powershell
& 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe' -u main.py `
  --model_name LightKG --dataset Grocery_and_Gourmet_Food `
  --emb_size 64 --n_layers 2 --cos_loss 1 `
  --beta_u 1e-6 --beta_i 1e-7 --contrastive_batch 64 `
  --include_attr 0 --lr 1e-3 --l2 1e-5 `
  --batch_size 2048 --eval_batch_size 2048 --epoch 20 `
  --topk 5,10,20 --metric NDCG,HR --gpu 0 --random_seed 2020 --num_workers 0
```

ML-1M 没有 `r_` 商品关系，只有题材属性，因此必须加入
`--include_attr 1`：

```powershell
& 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe' -u main.py `
  --model_name LightKG --dataset ml-1m `
  --emb_size 64 --n_layers 2 --cos_loss 1 `
  --beta_u 1e-5 --beta_i 1e-7 --contrastive_batch 64 `
  --include_attr 1 --lr 1e-3 --l2 1e-5 `
  --batch_size 2048 --eval_batch_size 2048 --epoch 8 `
  --topk 5,10,20 --metric NDCG,HR --gpu 0 --random_seed 2020 --num_workers 0
```

## 复现完整实验矩阵

在工作区根目录运行：

```powershell
& '.\experiments\run_experiments.ps1'
```

随后生成汇总表、分析笔记和图片：

```powershell
& 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe' .\experiments\collect_results.py
& 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe' .\experiments\analyze_results.py
& 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe' .\experiments\make_figures.py
```

## 评测协议

- 数据划分：ReChorus 1.0 提供的 leave-one-out 训练/验证/测试切分；
- 评测候选：每个测试正例加 99 个负例；
- 指标：`HR@5/10/20`、`NDCG@5/10/20`；
- 固定随机种子：2020；
- 统一训练预算：Grocery 20 轮，ML-1M 8 轮。

LightKG 论文使用 8:1:1 划分、全排序评测和 Recall/MRR，因此本仓库的绝对数值
与论文表格不直接可比；本项目的比较目的，是在 ReChorus 统一协议下衡量不同
算法的相对表现和训练效率。

## 主要结果

| 数据集 | 模型 | HR@10 | NDCG@10 | 秒/轮 |
|---|---|---:|---:|---:|
| Grocery | LightKG | 0.3748 | 0.1998 | 4.20 |
| Grocery | KDA | 0.6365 | 0.4226 | 10.90 |
| Grocery | SLRCPlus | 0.4213 | 0.2365 | 10.18 |
| Grocery | CFKG | 0.1040 | 0.0482 | 9.90 |
| ML-1M | LightKG | 0.4935 | 0.2716 | 41.86 |
| ML-1M | KDA | 0.8162 | 0.5850 | 187.06 |
| ML-1M | SLRCPlus | 0.4990 | 0.2759 | 93.72 |
| ML-1M | CFKG | 0.0914 | 0.0421 | 28.55 |

在 Grocery 的 `cos_loss=0` 消融中，LightKG 的 HR@10/NDCG@10 为
0.4740/0.2660，说明当前固定对比权重在该数据集和 20 轮预算下偏强。
完整结果见 `results/metrics.csv`，分析见报告。

## 许可

ReChorus 原项目采用 MIT License，见 `LICENSE`。
