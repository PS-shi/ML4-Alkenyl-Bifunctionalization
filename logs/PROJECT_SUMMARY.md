# Electrosynth-GAT 项目总结

> **电化学合成产率预测系统** —— 基于图注意力网络的烯烃双官能化反应产率预测
>
> 版本: v2.1 | 更新日期: 2026-01-16

---

## 📋 项目概述

本项目使用 **GATv2 (Graph Attention Network v2)** 模型预测电化学烯烃双官能化反应的产率。模型通过学习分子图结构和反应条件，对反应产率进行回归预测。

### 核心目标
- 输入：反应物分子结构 + 反应条件（溶剂、电解质、电极等）
- 输出：预测反应产率（0-100%）

### 应用场景
- 电化学合成条件优化
- 新反应条件推荐
- 产率预测与筛选

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    Electrosynth-GAT 架构                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   分子图 (SMILES)                                               │
│        ↓                                                        │
│   ┌─────────────────────────────────────┐                      │
│   │  GATv2 Graph Encoder (3层图注意力)   │                      │
│   │  - 输入: 42维原子特征 + 7维边特征    │                      │
│   │  - 隐藏层: 128维 × 4 heads          │                      │
│   │  - 输出: 128维节点嵌入              │                      │
│   └─────────────────────────────────────┘                      │
│        ↓                                                        │
│   ┌─────────────────────────────────────┐                      │
│   │  Core-Aware Pooling                 │                      │
│   │  - 提取3-4个反应中心核心原子特征     │                      │
│   │  - 多头注意力聚合                   │                      │
│   └─────────────────────────────────────┘                      │
│        ↓                                                        │
│   ┌─────────────────────────────────────┐                      │
│   │  Context Fusion                      │                      │
│   │  - 融合溶剂/电解质分子全局特征       │                      │
│   │  - 整合电极材料和电化学参数          │                      │
│   └─────────────────────────────────────┘                      │
│        ↓                                                        │
│   ┌─────────────────────────────────────┐                      │
│   │  Yield Predictor (MLP)               │                      │
│   │  - 输出: 预测产率 [0, 1]             │                      │
│   └─────────────────────────────────────┘                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 项目结构

```
ML4Akyl-Bifun_260115/
├── main.py                           # 主程序入口 (v2.1)
├── requirements.txt                  # Python依赖
├── README.md                         # 项目说明文档
│
├── src/                              # 核心源码模块
│   ├── __init__.py
│   ├── module1_graph_construction.py # 图数据构建 (956行)
│   ├── module2_dataset.py            # 数据集封装 (640行)
│   ├── module3_gat_model.py          # GAT模型定义与训练 (1030行)
│   └── module4_inference.py          # 推理引擎 (1145行)
│
├── scripts/                          # 辅助脚本
│   ├── clean_electrolytes.py         # 电解质数据清洗
│   ├── analyze_reagent_participation.py
│   ├── generate_chemical_space.py    # 化学空间表生成
│   └── ...
│
├── data/                             # 原始数据
│   ├── 260114/                       # 初始数据集
│   ├── 260114_filtered/              # 筛选数据集 v1
│   ├── 260115_filtered/              # 筛选数据集 v2
│   └── 260115_filtered_2/            # 当前使用的数据集 ⭐
│       ├── alkene_reactions_yield_below10.json
│       ├── alkene_reactions_yield_10to19.json
│       ├── alkene_reactions_yield_20to29.json
│       ├── ... (按产率区间划分)
│       └── alkene_reactions_yield_90to100.json
│
├── processed/                        # 处理后的数据
│   ├── electrosynth_dataset_v2.pt    # PyG数据集缓存
│   ├── vocab.pkl                     # 词典文件
│   ├── chemical_space.json           # 化学空间表
│   └── backups/                      # 历史版本备份
│
├── models/                           # 训练模型
│   ├── best_gat_model.pt             # 最佳模型
│   ├── fold_1_best_model.pt          # 各折最佳模型
│   ├── fold_2_best_model.pt
│   ├── fold_3_best_model.pt
│   ├── fold_4_best_model.pt
│   ├── fold_5_best_model.pt
│   └── backups/                      # 模型备份
│
└── logs/                             # 日志与可视化
    ├── cv_results.json               # 交叉验证结果
    ├── training_curves.png           # 训练曲线图
    └── ...
```

---

## 🔧 模块详解

### Module 1: 图数据构建 (`module1_graph_construction.py`)

**功能**: 将分子SMILES转换为PyTorch Geometric图数据

#### 原子特征 (42维)
| 特征 | 维度 | 说明 |
|------|------|------|
| 原子类型 | 16 | C, N, O, S, F, Cl, Br, I, P, Si, Se, Te, B, Ge, H, Unknown |
| 原子度数 | 7 | 0-6 |
| 形式电荷 | 5 | -2, -1, 0, 1, 2 |
| 杂化类型 | 6 | SP, SP2, SP3, SP3D, SP3D2, Unspecified |
| 芳香性 | 1 | 是否芳香原子 |
| 环内 | 1 | 是否在环内 |
| 氢原子数 | 5 | 0-4 |
| **Gasteiger电荷** | 1 | 部分原子电荷 |

#### 边特征 (7维)
| 特征 | 维度 | 说明 |
|------|------|------|
| 键类型 | 4 | Single, Double, Triple, Aromatic |
| 共轭性 | 1 | 是否共轭键 |
| 环内 | 1 | 是否在环内 |
| 立体化学 | 1 | 键立体化学信息 |

#### 核心原子识别
- 从 `alkene_info` 字段提取反应中心
- 支持3个或4个核心原子
- 正确识别新形成的C-C键和C-N键

---

### Module 2: 数据集封装 (`module2_dataset.py`)

**功能**: 构建词典、封装PyG InMemoryDataset

#### 词典 (ContextVocab)
- **电极材料**: graphite, platinum, carbon, nickel, reticulated vitreous carbon (RVC), 等
- **溶剂**: MeCN, DCM, DMF, DMSO, THF, MeOH, 等
- **电解质**: nBu4NBF4, LiClO4, Et4NBF4, 等
- **试剂/催化剂**: 从数据中自动提取

#### 数据版本管理
- 自动备份历史版本到 `processed/backups/`
- 按数据源和时间戳命名缓存文件
- 支持恢复历史版本

---

### Module 3: GAT模型 (`module3_gat_model.py`)

**功能**: GATv2模型定义、训练与交叉验证

#### 模型结构
```python
ElectrosynthGAT(
    node_in_dim=42,        # 原子特征维度
    edge_dim=7,            # 键特征维度
    hidden_dim=128,        # 隐藏层维度
    num_gat_layers=3,      # GAT 层数
    num_heads=4,           # 注意力头数
    dropout=0.2,           # Dropout率
)
```

#### 训练配置
| 参数 | 值 |
|------|-----|
| Epochs | 150 |
| Batch Size | 32 |
| Learning Rate | 1e-3 |
| Weight Decay | 1e-4 |
| K-Folds | 5 |
| Early Stopping | Spearman (patience=20) |
| Optimizer | AdamW |
| Scheduler | OneCycleLR |

#### 损失函数
```
Loss = MSE + 0.1 × (1 - Pearson)
```

---

### Module 4: 推理引擎 (`module4_inference.py`)

**功能**: 反应条件推荐与产率预测

#### 工作流程
1. **输入解析**: 解析反应物和产物SMILES
2. **条件生成**: 生成5000条候选反应条件组合
3. **批量预测**: 使用GAT模型预测每种条件的产率
4. **Top-K筛选**: 输出最优的Top-10条件推荐

#### 支持的预测维度
- 阳极材料 (anode)
- 阴极材料 (cathode)
- 电化学模式 (CCE/CPE/Divided/Undivided)
- 溶剂 (solvent)
- 电解质 (electrolyte)
- 试剂 (reagent)
- 催化剂 (catalyst)

---

## 📊 模型性能

### 5-Fold 交叉验证结果

| 指标 | 均值 | 标准差 |
|------|------|--------|
| **MAE** | 15.10% | ±0.37% |
| **RMSE** | 19.61% | ±0.27% |
| **R²** | 0.290 | ±0.009 |
| **Pearson** | 0.562 | ±0.011 |
| **Spearman** | 0.562 | ±0.012 |

> **最佳折**: Fold 4

### 性能分析
- MAE ~15% 表示平均预测误差约为15个百分点
- Spearman 0.56 表示模型能较好地保持产率排序
- R² 0.29 说明模型解释了约29%的产率方差

---

## 📈 数据集统计

### 当前数据源: `260115_filtered_2`

数据按产率区间划分为10个JSON文件:
- `alkene_reactions_yield_below10.json` - 产率 < 10%
- `alkene_reactions_yield_10to19.json` - 产率 10-19%
- `alkene_reactions_yield_20to29.json` - 产率 20-29%
- ... (以此类推)
- `alkene_reactions_yield_90to100.json` - 产率 90-100%

### 数据格式示例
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

## 🚀 使用方法

### 环境配置
```bash
# 创建虚拟环境
conda create -n electrosynth python=3.10
conda activate electrosynth

# 安装PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装PyG
pip install torch_geometric torch-scatter torch-sparse

# 安装其他依赖
pip install -r requirements.txt
```

### 运行命令

```bash
# 完整流程 (数据处理 + 5-Fold训练)
python main.py --full

# 仅数据处理
python main.py --process --force-reload

# 仅训练 (使用已处理的数据)
python main.py --train

# 推理 - 预测最佳反应条件
python main.py --inference \
    --reactants "C=Cc1ccccc1.NC#N" \
    --smiles "NCC(C#N)c1ccccc1"

# 查看历史备份
python main.py --list-backups

# 恢复备份
python main.py --restore vocab_20260115_123456.pkl
```

### 自定义训练参数
```bash
python main.py --train \
    --epochs 200 \
    --batch-size 64 \
    --lr 5e-4
```

---

## 🔑 技术亮点

### 1. GATv2 图注意力机制
- 使用动态注意力而非静态注意力
- 3层GAT允许电子效应通过3跳传递到反应中心
- 边特征参与注意力计算

### 2. Core-Aware Pooling
- 使用注意力机制聚合核心原子特征
- 支持可变数量的核心原子 (3或4个)
- 自动识别反应中心

### 3. 多模态特征融合
- 整合分子图特征和反应条件
- 溶剂/电解质使用分子描述符
- 电极材料使用嵌入向量

### 4. 数据版本管理
- 自动备份历史训练数据
- 支持版本回溯
- 便于对比不同数据集的效果

---

## 📝 依赖版本

| 包名 | 版本要求 |
|------|----------|
| Python | ≥ 3.10 |
| PyTorch | ≥ 2.0.0 |
| torch_geometric | ≥ 2.3.0 |
| RDKit | ≥ 2023.3.1 |
| NumPy | ≥ 1.24.0 |
| SciPy | ≥ 1.10.0 |
| scikit-learn | ≥ 1.2.0 |
| matplotlib | ≥ 3.7.0 |

---

## 📄 许可证

MIT License

---

## 📧 联系方式

如有问题或建议，请联系项目维护者。

---

*文档生成时间: 2026-01-16*





