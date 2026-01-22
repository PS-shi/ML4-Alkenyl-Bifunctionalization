"""
=============================================================================
Module 3: GAT模型构建与交叉验证 (GAT Model & CV) - v2.0
=============================================================================
更新日志 (2026-01-14):
- 早停机制改用Spearman相关系数作为指标
- 展示R²指标
- 适配新数据格式: 分子全局特征、可变核心原子数(3或4)
- Context Fusion整合reagent/solvent/catalyst/electrolyte全局特征

架构:
Part A: Graph Encoder (GATv2) - 3层GATv2Conv
Part B: Core-Aware Pooling - 支持3或4个核心原子
Part C: Context Fusion - 融合分子全局特征和电化学参数
Part D: Predictor - MLP回归层输出产率
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_add_pool, BatchNorm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import matplotlib.pyplot as plt

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Part A: Graph Encoder (GATv2)
# ============================================================================

class GATEncoder(nn.Module):
    """
    图注意力编码器
    
    使用3层GATv2Conv，让电子效应可以通过3跳传递到反应中心
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
        edge_dim: int = 7,
        add_self_loops: bool = True
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 输入投影
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        
        # GAT层
        self.gat_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = hidden_channels if i == 0 else hidden_channels * heads
            out_dim = out_channels if i == num_layers - 1 else hidden_channels
            num_heads = 1 if i == num_layers - 1 else heads
            
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    heads=num_heads,
                    dropout=dropout,
                    edge_dim=edge_dim,
                    add_self_loops=add_self_loops,
                    concat=True if i < num_layers - 1 else False
                )
            )
            
            norm_dim = out_dim * num_heads if i < num_layers - 1 else out_dim
            self.batch_norms.append(BatchNorm(norm_dim))
        
        # 残差连接投影
        self.residual_proj = nn.Linear(hidden_channels, out_channels)
    
    def forward(
        self, 
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor = None,
        batch: torch.Tensor = None
    ) -> torch.Tensor:
        # 输入投影
        x = self.input_proj(x)
        x = F.elu(x)
        
        # 保存用于残差连接
        residual = x
        
        # GAT层
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.batch_norms)):
            x = gat(x, edge_index, edge_attr)
            x = bn(x)
            
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 残差连接
        x = x + self.residual_proj(residual)
        
        return x


# ============================================================================
# Part B: Core-Aware Pooling (支持3或4个核心原子)
# ============================================================================

class CoreAwarePooling(nn.Module):
    """
    核心感知池化层 v2.0
    
    支持可变数量的核心原子(3或4个)
    使用注意力机制而非固定位置编码
    """
    
    def __init__(
        self,
        node_dim: int = 128,
        max_core_atoms: int = 4,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.node_dim = node_dim
        self.max_core_atoms = max_core_atoms
        
        # 自注意力层处理核心原子交互
        self.self_attention = nn.MultiheadAttention(
            embed_dim=node_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(node_dim)
        self.norm2 = nn.LayerNorm(node_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(node_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, node_dim)
        )
        
        # 输出投影（使用注意力池化）
        self.query = nn.Parameter(torch.randn(1, 1, node_dim))
        self.output_attention = nn.MultiheadAttention(
            embed_dim=node_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.output_proj = nn.Linear(node_dim, node_dim * 2)
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        core_indices: torch.Tensor,
        num_core_atoms: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            node_embeddings: [total_nodes, node_dim]
            core_indices: [batch_size, max_core_atoms] (填充-1)
            num_core_atoms: [batch_size] 每个样本的核心原子数
            batch: [total_nodes]
        """
        batch_size = core_indices.size(0)
        device = node_embeddings.device
        
        # 计算批次偏移量
        batch_ptr = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
        for i in range(batch_size):
            batch_ptr[i + 1] = batch_ptr[i] + (batch == i).sum()
        
        # 提取核心原子嵌入
        core_embeddings_list = []
        masks = []
        
        for i in range(batch_size):
            n_cores = num_core_atoms[i].item()
            indices = core_indices[i, :n_cores] + batch_ptr[i]
            
            # 提取有效核心原子
            core_emb = node_embeddings[indices]  # [n_cores, node_dim]
            
            # 填充到max_core_atoms
            if n_cores < self.max_core_atoms:
                padding = torch.zeros(
                    self.max_core_atoms - n_cores, 
                    self.node_dim, 
                    device=device
                )
                core_emb = torch.cat([core_emb, padding], dim=0)
            
            core_embeddings_list.append(core_emb)
            
            # 创建掩码
            mask = torch.zeros(self.max_core_atoms, dtype=torch.bool, device=device)
            mask[n_cores:] = True  # 填充位置为True
            masks.append(mask)
        
        # [batch_size, max_core_atoms, node_dim]
        core_embeddings = torch.stack(core_embeddings_list, dim=0)
        # [batch_size, max_core_atoms]
        key_padding_mask = torch.stack(masks, dim=0)
        
        # 自注意力
        attn_out, _ = self.self_attention(
            core_embeddings, core_embeddings, core_embeddings,
            key_padding_mask=key_padding_mask
        )
        core_embeddings = self.norm1(core_embeddings + attn_out)
        
        # FFN
        ffn_out = self.ffn(core_embeddings)
        core_embeddings = self.norm2(core_embeddings + ffn_out)
        
        # 使用注意力池化得到固定维度输出
        query = self.query.expand(batch_size, -1, -1)
        pooled, _ = self.output_attention(
            query, core_embeddings, core_embeddings,
            key_padding_mask=key_padding_mask
        )
        pooled = pooled.squeeze(1)  # [batch_size, node_dim]
        
        output = self.output_proj(pooled)  # [batch_size, node_dim * 2]
        
        return output


# ============================================================================
# Part C: Context Fusion (整合分子全局特征)
# ============================================================================

class ContextFusion(nn.Module):
    """
    环境融合层 v2.0
    
    整合:
    - 反应中心向量 (从核心原子池化得到)
    - 分子全局特征 (reagent/solvent/catalyst/electrolyte, 各32维)
    - 电化学参数 (4维)
    - 电极嵌入 (阳极/阴极)
    - 电化学模式嵌入
    """
    
    def __init__(
        self,
        reaction_dim: int = 256,
        mol_feature_dim: int = 32,
        echem_dim: int = 4,
        anode_vocab_size: int = 50,
        cathode_vocab_size: int = 50,
        mode_vocab_size: int = 3,
        embedding_dim: int = 16,
        output_dim: int = 256,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # 电极嵌入
        self.anode_embedding = nn.Embedding(anode_vocab_size, embedding_dim)
        self.cathode_embedding = nn.Embedding(cathode_vocab_size, embedding_dim)
        self.mode_embedding = nn.Embedding(mode_vocab_size, embedding_dim)
        
        # 分子特征投影 (降维避免过拟合)
        self.reagent_proj = nn.Linear(mol_feature_dim, 16)
        self.solvent_proj = nn.Linear(mol_feature_dim, 16)
        self.catalyst_proj = nn.Linear(mol_feature_dim, 16)
        self.electrolyte_proj = nn.Linear(mol_feature_dim, 16)
        
        # 电化学参数投影
        self.echem_proj = nn.Linear(echem_dim, 16)
        
        # 总维度计算
        # reaction(256) + 4*mol(4*16=64) + echem(16) + anode(16) + cathode(16) + mode(16)
        total_dim = reaction_dim + 64 + 16 + 16 + 16 + 16
        
        # 融合MLP
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )
    
    def forward(
        self,
        reaction_vector: torch.Tensor,
        reagent_features: torch.Tensor,
        solvent_features: torch.Tensor,
        catalyst_features: torch.Tensor,
        electrolyte_features: torch.Tensor,
        echem_vector: torch.Tensor,
        electrode_indices: torch.Tensor,
        mode_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            reaction_vector: [batch, reaction_dim]
            reagent_features: [batch, 32]
            solvent_features: [batch, 32]
            catalyst_features: [batch, 32]
            electrolyte_features: [batch, 32]
            echem_vector: [batch, 4]
            electrode_indices: [batch, 2]
            mode_index: [batch, 1]
        """
        # 投影分子特征
        reagent = self.reagent_proj(reagent_features)
        solvent = self.solvent_proj(solvent_features)
        catalyst = self.catalyst_proj(catalyst_features)
        electrolyte = self.electrolyte_proj(electrolyte_features)
        
        # 投影电化学参数
        echem = self.echem_proj(echem_vector)
        
        # 电极嵌入 (添加索引范围检查，防止越界)
        anode_idx = electrode_indices[:, 0].clamp(0, self.anode_embedding.num_embeddings - 1)
        cathode_idx = electrode_indices[:, 1].clamp(0, self.cathode_embedding.num_embeddings - 1)
        anode = self.anode_embedding(anode_idx)
        cathode = self.cathode_embedding(cathode_idx)
        
        # 模式嵌入 (添加索引范围检查)
        mode_idx = mode_index.squeeze(-1).clamp(0, self.mode_embedding.num_embeddings - 1)
        mode = self.mode_embedding(mode_idx)
        
        # 拼接
        combined = torch.cat([
            reaction_vector,
            reagent, solvent, catalyst, electrolyte,
            echem, anode, cathode, mode
        ], dim=-1)
        
        return self.fusion(combined)


# ============================================================================
# Part D: 完整模型
# ============================================================================

class ElectrosynthGAT(nn.Module):
    """
    电化学合成产率预测的GAT模型 v2.0
    """
    
    def __init__(
        self,
        node_in_dim: int = 42,
        edge_dim: int = 7,
        hidden_dim: int = 128,
        num_gat_layers: int = 3,
        num_heads: int = 4,
        mol_feature_dim: int = 32,
        vocab_sizes: Dict[str, int] = None,
        dropout: float = 0.2
    ):
        super().__init__()
        
        if vocab_sizes is None:
            vocab_sizes = {'anode': 50, 'cathode': 50, 'mode': 3}
        
        # Graph Encoder
        self.encoder = GATEncoder(
            in_channels=node_in_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            num_layers=num_gat_layers,
            heads=num_heads,
            dropout=dropout,
            edge_dim=edge_dim
        )
        
        # Core-Aware Pooling
        self.core_pooling = CoreAwarePooling(
            node_dim=hidden_dim,
            max_core_atoms=4,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Context Fusion
        self.context_fusion = ContextFusion(
            reaction_dim=hidden_dim * 2,
            mol_feature_dim=mol_feature_dim,
            echem_dim=4,
            anode_vocab_size=vocab_sizes.get('anode', 50),
            cathode_vocab_size=vocab_sizes.get('cathode', 50),
            mode_vocab_size=vocab_sizes.get('mode', 3),
            output_dim=hidden_dim * 2,
            dropout=dropout
        )
        
        # Predictor
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 全局池化
        self.global_pool = global_mean_pool
    
    def forward(self, data) -> torch.Tensor:
        # 编码分子图
        node_embeddings = self.encoder(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch
        )
        
        # 获取num_core_atoms
        if hasattr(data, 'num_core_atoms'):
            if isinstance(data.num_core_atoms, int):
                num_core_atoms = torch.tensor([data.num_core_atoms], device=data.x.device)
            else:
                num_core_atoms = data.num_core_atoms
        else:
            # 默认4个
            batch_size = data.core_indices.size(0) // 4 if data.core_indices.dim() == 1 else data.core_indices.size(0)
            num_core_atoms = torch.full((batch_size,), 4, device=data.x.device)
        
        # 核心原子池化
        core_indices = data.core_indices.view(-1, 4)
        reaction_vector = self.core_pooling(
            node_embeddings,
            core_indices,
            num_core_atoms,
            data.batch
        )
        
        # 环境融合
        fused = self.context_fusion(
            reaction_vector,
            data.reagent_features.view(-1, 32),
            data.solvent_features.view(-1, 32),
            data.catalyst_features.view(-1, 32),
            data.electrolyte_features.view(-1, 32),
            data.echem_vector.view(-1, 4),
            data.electrode_indices.view(-1, 2),
            data.mode_index.view(-1, 1)
        )
        
        # 预测
        yield_pred = self.predictor(fused)
        
        return yield_pred


# ============================================================================
# 损失函数
# ============================================================================

class CombinedLoss(nn.Module):
    """
    组合损失函数
    
    Loss = MSE + alpha * (1 - Pearson)
    """
    
    def __init__(self, alpha: float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        mse_loss = self.mse(pred.squeeze(), target.squeeze())
        
        pred_flat = pred.squeeze()
        target_flat = target.squeeze()
        
        if len(pred_flat) > 1:
            pred_mean = pred_flat.mean()
            target_mean = target_flat.mean()
            
            pred_centered = pred_flat - pred_mean
            target_centered = target_flat - target_mean
            
            cov = (pred_centered * target_centered).sum()
            pred_std = (pred_centered ** 2).sum().sqrt()
            target_std = (target_centered ** 2).sum().sqrt()
            
            pearson = cov / (pred_std * target_std + 1e-8)
            pearson_loss = 1 - pearson
        else:
            pearson_loss = torch.tensor(0.0, device=pred.device)
            pearson = torch.tensor(0.0, device=pred.device)
        
        total_loss = mse_loss + self.alpha * pearson_loss
        
        return total_loss, {
            'mse': mse_loss.item(),
            'pearson': pearson.item()
        }


# ============================================================================
# 评估指标
# ============================================================================

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """
    计算全面的评估指标
    
    包括: MAE, RMSE, Pearson, Spearman, R²
    """
    pred = pred.flatten()
    target = target.flatten()
    
    # MAE
    mae = np.mean(np.abs(pred - target))
    
    # RMSE
    rmse = np.sqrt(np.mean((pred - target) ** 2))
    
    # Pearson相关系数
    if len(pred) > 1:
        pearson, pearson_p = pearsonr(pred, target)
    else:
        pearson, pearson_p = 0.0, 1.0
    
    # Spearman相关系数
    if len(pred) > 1:
        spearman, spearman_p = spearmanr(pred, target)
    else:
        spearman, spearman_p = 0.0, 1.0
    
    # R²
    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - np.mean(target)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'pearson': pearson,
        'pearson_p': pearson_p,
        'spearman': spearman,
        'spearman_p': spearman_p,
        'r2': r2
    }


# ============================================================================
# 训练和评估
# ============================================================================

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler=None
) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        batch = batch.to(device)
        
        optimizer.zero_grad()
        
        pred = model(batch)
        loss, loss_dict = criterion(pred, batch.y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item() * batch.num_graphs
        all_preds.extend(pred.detach().cpu().numpy().flatten())
        all_targets.extend(batch.y.detach().cpu().numpy().flatten())
    
    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(np.array(all_preds), np.array(all_targets))
    metrics['loss'] = avg_loss
    
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """评估模型"""
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        batch = batch.to(device)
        
        pred = model(batch)
        loss, _ = criterion(pred, batch.y)
        
        total_loss += loss.item() * batch.num_graphs
        all_preds.extend(pred.cpu().numpy().flatten())
        all_targets.extend(batch.y.cpu().numpy().flatten())
    
    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(np.array(all_preds), np.array(all_targets))
    metrics['loss'] = avg_loss
    
    return metrics, np.array(all_preds), np.array(all_targets)


# ============================================================================
# 5-Fold交叉验证
# ============================================================================

@dataclass
class TrainingConfig:
    """训练配置"""
    num_epochs: int = 150
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_folds: int = 5
    random_state: int = 42
    early_stopping_patience: int = 20
    early_stopping_metric: str = 'spearman'  # 使用Spearman作为早停指标
    save_dir: str = 'models'
    log_dir: str = 'logs'


def run_cross_validation(
    dataset,
    vocab_sizes: Dict[str, int],
    config: TrainingConfig = None,
    device: torch.device = None
) -> Dict[str, Any]:
    """
    运行5-Fold交叉验证
    
    早停机制使用Spearman相关系数
    """
    if config is None:
        config = TrainingConfig()
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 配置日志
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(config.log_dir, 'module3_gat_training.log')
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info("=" * 60)
    logger.info("Module 3: GAT训练与5-Fold交叉验证 (v2.0)")
    logger.info("=" * 60)
    logger.info(f"设备: {device}")
    logger.info(f"数据集大小: {len(dataset)}")
    logger.info(f"早停指标: {config.early_stopping_metric}")
    
    # 检查数据集大小
    if len(dataset) < config.num_folds:
        error_msg = (
            f"❌ 错误: 数据集大小 ({len(dataset)}) 小于交叉验证折数 ({config.num_folds})!\n"
            f"   无法进行 {config.num_folds}-Fold 交叉验证。\n"
            f"   可能原因:\n"
            f"   1. 使用了旧的缓存文件（数据量少）\n"
            f"   2. 数据源文件中的数据量不足\n"
            f"   解决方案:\n"
            f"   1. 删除缓存文件并重新处理: 删除 processed/electrosynth_dataset_v2.pt 和 processed/vocab.pkl\n"
            f"   2. 使用 force_reload=True 强制重新处理数据\n"
            f"   3. 检查数据源路径是否正确: {dataset.json_path if hasattr(dataset, 'json_path') else 'unknown'}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    Path(config.save_dir).mkdir(parents=True, exist_ok=True)
    
    # K-Fold分割
    kfold = KFold(n_splits=config.num_folds, shuffle=True, random_state=config.random_state)
    
    fold_results = []
    best_fold_idx = -1
    best_fold_metric = -float('inf')
    
    indices = list(range(len(dataset)))
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
        logger.info(f"\n{'='*40}")
        logger.info(f"Fold {fold + 1}/{config.num_folds}")
        logger.info(f"{'='*40}")
        logger.info(f"训练集: {len(train_idx)}, 验证集: {len(val_idx)}")
        
        # 创建数据加载器
        train_dataset = [dataset[i] for i in train_idx]
        val_dataset = [dataset[i] for i in val_idx]
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size, 
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.batch_size, 
            shuffle=False,
            num_workers=0
        )
        
        # 初始化模型
        model = ElectrosynthGAT(
            node_in_dim=dataset[0].x.size(1),
            edge_dim=dataset[0].edge_attr.size(1) if dataset[0].edge_attr.size(0) > 0 else 7,
            hidden_dim=128,
            num_gat_layers=3,
            num_heads=4,
            mol_feature_dim=32,
            vocab_sizes=vocab_sizes,
            dropout=0.2
        ).to(device)
        
        criterion = CombinedLoss(alpha=0.1)
        optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        scheduler = OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            epochs=config.num_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.1
        )
        
        # 训练循环
        best_val_metric = -float('inf')
        best_val_metrics = None
        patience_counter = 0
        
        train_history = []
        val_history = []
        
        for epoch in range(config.num_epochs):
            # 训练
            train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, device, scheduler
            )
            
            # 验证
            val_metrics, val_preds, val_targets = evaluate(
                model, val_loader, criterion, device
            )
            
            train_history.append(train_metrics)
            val_history.append(val_metrics)
            
            # 使用Spearman作为早停指标
            current_metric = val_metrics[config.early_stopping_metric]
            
            if current_metric > best_val_metric:
                best_val_metric = current_metric
                best_val_metrics = val_metrics.copy()
                patience_counter = 0
                
                # 保存最佳模型
                fold_model_path = os.path.join(config.save_dir, f'fold_{fold+1}_best_model.pt')
                torch.save({
                    'fold': fold,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_metrics': best_val_metrics,
                    'vocab_sizes': vocab_sizes
                }, fold_model_path)
            else:
                patience_counter += 1
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(
                    f"Epoch {epoch+1:3d} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Val MAE: {val_metrics['mae']*100:.2f}% | "
                    f"Val R²: {val_metrics['r2']:.4f} | "
                    f"Val Spearman: {val_metrics['spearman']:.4f} | "
                    f"Val Pearson: {val_metrics['pearson']:.4f}"
                )
            
            # Early stopping (基于Spearman)
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1} (Spearman未改善)")
                break
        
        # 记录这一折的最佳结果
        logger.info(f"\nFold {fold + 1} 最佳验证集性能:")
        logger.info(f"  MAE: {best_val_metrics['mae']*100:.2f}%")
        logger.info(f"  RMSE: {best_val_metrics['rmse']*100:.2f}%")
        logger.info(f"  R²: {best_val_metrics['r2']:.4f}")
        logger.info(f"  Pearson: {best_val_metrics['pearson']:.4f}")
        logger.info(f"  Spearman: {best_val_metrics['spearman']:.4f}")
        
        fold_results.append({
            'fold': fold + 1,
            'best_metrics': best_val_metrics,
            'train_history': train_history,
            'val_history': val_history
        })
        
        # 检查是否是最佳折
        if best_val_metrics[config.early_stopping_metric] > best_fold_metric:
            best_fold_metric = best_val_metrics[config.early_stopping_metric]
            best_fold_idx = fold
    
    # 汇总统计
    logger.info("\n" + "=" * 60)
    logger.info("5-Fold 交叉验证汇总")
    logger.info("=" * 60)
    
    mae_scores = [r['best_metrics']['mae'] for r in fold_results]
    rmse_scores = [r['best_metrics']['rmse'] for r in fold_results]
    r2_scores = [r['best_metrics']['r2'] for r in fold_results]
    pearson_scores = [r['best_metrics']['pearson'] for r in fold_results]
    spearman_scores = [r['best_metrics']['spearman'] for r in fold_results]
    
    logger.info(f"MAE:      {np.mean(mae_scores)*100:.2f}% ± {np.std(mae_scores)*100:.2f}%")
    logger.info(f"RMSE:     {np.mean(rmse_scores)*100:.2f}% ± {np.std(rmse_scores)*100:.2f}%")
    logger.info(f"R²:       {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
    logger.info(f"Pearson:  {np.mean(pearson_scores):.4f} ± {np.std(pearson_scores):.4f}")
    logger.info(f"Spearman: {np.mean(spearman_scores):.4f} ± {np.std(spearman_scores):.4f}")
    
    # 复制最佳模型
    best_model_src = os.path.join(config.save_dir, f'fold_{best_fold_idx+1}_best_model.pt')
    best_model_dst = os.path.join(config.save_dir, 'best_gat_model.pt')
    
    import shutil
    shutil.copy(best_model_src, best_model_dst)
    logger.info(f"\n最佳模型 (Fold {best_fold_idx+1}) 已保存: {best_model_dst}")
    
    # 保存结果
    results = {
        'fold_results': fold_results,
        'summary': {
            'mae_mean': float(np.mean(mae_scores)),
            'mae_std': float(np.std(mae_scores)),
            'rmse_mean': float(np.mean(rmse_scores)),
            'rmse_std': float(np.std(rmse_scores)),
            'r2_mean': float(np.mean(r2_scores)),
            'r2_std': float(np.std(r2_scores)),
            'pearson_mean': float(np.mean(pearson_scores)),
            'pearson_std': float(np.std(pearson_scores)),
            'spearman_mean': float(np.mean(spearman_scores)),
            'spearman_std': float(np.std(spearman_scores))
        },
        'best_fold': best_fold_idx + 1,
        'config': config.__dict__
    }
    
    results_path = os.path.join(config.log_dir, 'cv_results.json')
    with open(results_path, 'w') as f:
        json.dump({k: v for k, v in results.items() if k != 'fold_results'}, f, indent=2)
    
    logger.info("=" * 60)
    logger.info("Module 3 完成!")
    logger.info("=" * 60)
    
    return results


# ============================================================================
# 可视化
# ============================================================================

def plot_training_curves(fold_results: List[Dict], save_path: str = None):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results)))
    
    for i, result in enumerate(fold_results):
        train_loss = [h['loss'] for h in result['train_history']]
        val_loss = [h['loss'] for h in result['val_history']]
        val_r2 = [h['r2'] for h in result['val_history']]
        val_mae = [h['mae'] * 100 for h in result['val_history']]
        val_spearman = [h['spearman'] for h in result['val_history']]
        val_pearson = [h['pearson'] for h in result['val_history']]
        
        epochs = range(1, len(train_loss) + 1)
        
        axes[0, 0].plot(epochs, train_loss, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
        axes[0, 1].plot(epochs, val_loss, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
        axes[0, 2].plot(epochs, val_mae, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
        axes[1, 0].plot(epochs, val_r2, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
        axes[1, 1].plot(epochs, val_spearman, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
        axes[1, 2].plot(epochs, val_pearson, color=colors[i], alpha=0.7, label=f'Fold {i+1}')
    
    axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Validation Loss'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].set_xlabel('Epoch'); axes[0, 2].set_ylabel('MAE (%)')
    axes[0, 2].set_title('Validation MAE'); axes[0, 2].legend(); axes[0, 2].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('R²')
    axes[1, 0].set_title('Validation R²'); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('Spearman')
    axes[1, 1].set_title('Validation Spearman (Early Stop Metric)'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].set_xlabel('Epoch'); axes[1, 2].set_ylabel('Pearson')
    axes[1, 2].set_title('Validation Pearson'); axes[1, 2].legend(); axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()


# ============================================================================
# 测试入口
# ============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    from src.module2_dataset import create_dataset
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    print("加载数据集...")
    dataset = create_dataset(
        root='.',
        json_path='data/260115_filtered_2',
        force_reload=False  # 如果数据集太小，改为 True 强制重新处理
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 检查数据集大小
    if len(dataset) < 5:
        print(f"\n⚠️  警告: 数据集只有 {len(dataset)} 个样本，无法进行5-Fold交叉验证！")
        print("   建议:")
        print("   1. 删除缓存文件: processed/electrosynth_dataset_v2.pt 和 processed/vocab.pkl")
        print("   2. 将 force_reload=True 强制重新处理数据")
        print("   3. 检查数据源路径是否正确")
        sys.exit(1)
    
    vocab_sizes = dataset.vocab.get_vocab_sizes()
    print(f"词典大小: {vocab_sizes}")
    
    config = TrainingConfig(
        num_epochs=150,
        batch_size=32,
        learning_rate=1e-3,
        num_folds=5,
        early_stopping_patience=20,
        early_stopping_metric='spearman'  # 使用Spearman作为早停指标
    )
    
    results = run_cross_validation(dataset, vocab_sizes, config, device)
    
    plot_training_curves(results['fold_results'], save_path='logs/training_curves.png')
    
    print("\n训练完成!")
    print(f"平均MAE: {results['summary']['mae_mean']*100:.2f}%")
    print(f"平均R²: {results['summary']['r2_mean']:.4f}")
    print(f"平均Spearman: {results['summary']['spearman_mean']:.4f}")
