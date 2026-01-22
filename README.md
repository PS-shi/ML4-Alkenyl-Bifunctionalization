# ML4-Alkenyl-Bifunctionalization

**电化学烯烃双官能化反应机器学习预测系统** —— 基于图注意力网络(GATv2)的产率预测

---

## 项目概述

本项目使用 **GATv2 (Graph Attention Network v2)** 模型预测电化学烯烃双官能化反应的产率。模型通过学习分子图结构和反应条件，对反应产率进行回归预测。

### 核心架构

```
分子图 (SMILES)
     ↓
GATv2 Graph Encoder (3层图注意力) 
     ↓
Core-Aware Pooling (提取反应中心特征)
     ↓
Context Fusion (融合反应条件)
     ↓
Yield Prediction (产率预测)
```

### 技术特点

- **GATv2 编码器**: 3层图注意力网络，捕获分子内部电子效应的长程传递
- **Core-Aware Pooling**: 基于注意力机制提取反应中心（3-4个核心原子）特征
- **多模态融合**: 整合溶剂、电解质、电极等反应条件的分子特征
- **5-Fold 交叉验证**: 确保模型的鲁棒性和泛化能力

---

## 项目结构

```
ML4Akyl-Bifun/
├── main.py                           # 主程序入口
├── src/
│   ├── __init__.py
│   ├── module1_graph_construction.py # 图数据构建
│   ├── module2_dataset.py            # 数据集封装
│   ├── module3_gat_model.py          # GAT模型定义与训练
│   └── module4_inference.py          # 推理引擎
├── data/
│   ├── 260114/                       # 原始数据
│   └── 260114_filtered/              # 筛选后数据
├── processed/                        # 处理后的数据集
├── models/                           # 训练好的模型
├── logs/                             # 日志文件
└── requirements.txt                  # 依赖配置
```

---

## 安装

### 1. 创建虚拟环境

```bash
conda create -n electrosynth python=3.10
conda activate electrosynth
```

### 2. 安装 PyTorch

根据你的 CUDA 版本选择安装命令：

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU 版本
pip install torch torchvision torchaudio
```

### 3. 安装 PyTorch Geometric

```bash
pip install torch_geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

### 4. 安装其他依赖

```bash
pip install -r requirements.txt
```

---

## 使用方法

### 完整流程

```bash
# 数据处理 + 5-Fold 训练
python main.py --full
```

### 分步执行

```bash
# Step 1: 数据处理
python main.py --process

# Step 2: 模型训练
python main.py --train

# Step 3: 推理
python main.py --inference --smiles "CC(=O)c1ccccc1" --cores "0,1,2,3"
```

### 自定义训练参数

```bash
python main.py --train \
    --epochs 200 \
    --batch-size 64 \
    --lr 5e-4
```

---

## 模块说明

### Module 1: 图数据构建

将分子 SMILES 转换为 PyTorch Geometric 图数据：
- **节点特征 (42维)**: 原子类型、杂化、电荷、芳香性等
- **边特征 (7维)**: 键类型、共轭性、是否在环内等
- **核心原子索引**: 识别反应中心的 3-4 个核心原子

### Module 2: 数据集封装

- 构建电极材料词典
- 提取分子全局特征（溶剂、电解质等）
- 封装为 PyG InMemoryDataset

### Module 3: GAT 模型

```python
ElectrosynthGAT(
    node_in_dim=42,      # 原子特征维度
    edge_dim=7,          # 键特征维度
    hidden_dim=128,      # 隐藏层维度
    num_gat_layers=3,    # GAT 层数
    num_heads=4,         # 注意力头数
)
```

**损失函数**: MSE + 0.1 × (1 - Pearson)

**早停指标**: Spearman 相关系数

### Module 4: 推理引擎

- 生成多种反应条件组合
- 批量预测产率
- 多样性过滤，返回 Top-K 推荐条件

---

## 数据格式

输入 JSON 数据示例：

```json
{
  "reaction_index": 220,
  "reaction_smiles": "C=Cc1ccccc1.COc1cccc(C=NNc2ccccc2)c1>>...",
  "productYIELD": "85",
  "solvents": {"smiles": ["CC#N"]},
  "reagents": {"smiles": ["[Na+].[I-]"]},
  "electrochemistry_params": {
    "anode": "graphite",
    "cathode": "platinum",
    "mode": "CCE",
    "current_density": "10 mA/cm2"
  },
  "alkene_info": {
    "alkene_atoms": [24, 17],
    "connections_c1": [23, 8],
    "connections_c2": [16, 10]
  }
}
```

---

## 模型性能

5-Fold 交叉验证结果（参考值）:

| 指标 | 均值 | 标准差 |
|------|------|--------|
| MAE | ~15% | ±2% |
| RMSE | ~20% | ±3% |
| R² | ~0.5 | ±0.05 |
| Spearman | ~0.7 | ±0.05 |

---

## License

MIT License
