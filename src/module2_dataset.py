"""
=============================================================================
Module 2: 环境向量化与数据集封装 (Context & Dataset) - v2.1
=============================================================================
更新日志 (2026-01-15):
- 添加数据版本管理和自动备份功能
- 支持按数据源和时间戳命名缓存文件
- 方便对比不同版本的训练数据

更新日志 (2026-01-14):
- 整合分子全局特征 (reagent/solvent/catalyst/electrolyte)
- 优化特征维度，避免过拟合
- 支持可变数量的核心原子 (3或4个)

主要功能:
1. 为溶剂、试剂、电极建立词典（Vocab）
2. 将反应条件转换为索引张量
3. 实现ElectrosynthGraphDataset（继承InMemoryDataset）
4. 整合分子全局特征
5. 自动备份历史版本数据
"""

import os
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
from datetime import datetime
import pickle

import torch
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

# 导入Module 1
try:
    from .module1_graph_construction import build_dataset_from_json
except ImportError:
    # 直接运行时使用绝对导入
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.module1_graph_construction import build_dataset_from_json

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# 版本管理工具
# ============================================================================

def get_data_source_name(json_path: str) -> str:
    """从json_path提取数据源名称"""
    if not json_path:
        return "unknown"
    path = Path(json_path)
    return path.name if path.is_dir() else path.stem


def get_timestamp() -> str:
    """获取当前时间戳"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def backup_existing_files(processed_dir: str, backup_dir: str = None):
    """
    备份现有的处理文件到backups目录
    
    Args:
        processed_dir: processed目录路径
        backup_dir: 备份目录路径，默认为processed/backups
    """
    if backup_dir is None:
        backup_dir = os.path.join(processed_dir, 'backups')
    
    os.makedirs(backup_dir, exist_ok=True)
    
    # 需要备份的文件
    files_to_backup = [
        'electrosynth_dataset_v2.pt',
        'vocab.pkl'
    ]
    
    timestamp = get_timestamp()
    backed_up = []
    
    for filename in files_to_backup:
        src_path = os.path.join(processed_dir, filename)
        if os.path.exists(src_path):
            # 获取文件修改时间作为版本标识
            mtime = os.path.getmtime(src_path)
            mtime_str = datetime.fromtimestamp(mtime).strftime("%Y%m%d_%H%M%S")
            
            # 新文件名: 原名_时间戳.扩展名
            name, ext = os.path.splitext(filename)
            backup_name = f"{name}_{mtime_str}{ext}"
            dst_path = os.path.join(backup_dir, backup_name)
            
            # 如果备份文件已存在，跳过
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
                backed_up.append(backup_name)
                logger.info(f"已备份: {filename} -> backups/{backup_name}")
    
    return backed_up


def list_backups(processed_dir: str) -> List[Dict[str, Any]]:
    """
    列出所有备份文件
    
    Returns:
        备份文件信息列表
    """
    backup_dir = os.path.join(processed_dir, 'backups')
    if not os.path.exists(backup_dir):
        return []
    
    backups = []
    for filename in sorted(os.listdir(backup_dir), reverse=True):
        filepath = os.path.join(backup_dir, filename)
        if filename.endswith('.pt') or filename.endswith('.pkl'):
            stat = os.stat(filepath)
            backups.append({
                'filename': filename,
                'path': filepath,
                'size_mb': stat.st_size / (1024 * 1024),
                'modified': datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            })
    
    return backups


def restore_backup(processed_dir: str, backup_filename: str) -> bool:
    """
    恢复指定的备份文件
    
    Args:
        processed_dir: processed目录路径
        backup_filename: 备份文件名
    
    Returns:
        是否成功恢复
    """
    backup_dir = os.path.join(processed_dir, 'backups')
    backup_path = os.path.join(backup_dir, backup_filename)
    
    if not os.path.exists(backup_path):
        logger.error(f"备份文件不存在: {backup_filename}")
        return False
    
    # 确定目标文件名
    if 'electrosynth_dataset' in backup_filename:
        target_name = 'electrosynth_dataset_v2.pt'
    elif 'vocab' in backup_filename:
        target_name = 'vocab.pkl'
    else:
        logger.error(f"无法识别的备份文件类型: {backup_filename}")
        return False
    
    target_path = os.path.join(processed_dir, target_name)
    
    # 备份当前文件
    backup_existing_files(processed_dir, backup_dir)
    
    # 恢复
    shutil.copy2(backup_path, target_path)
    logger.info(f"已恢复: {backup_filename} -> {target_name}")
    
    return True


# ============================================================================
# 词典构建器
# ============================================================================

class ContextVocab:
    """
    环境特征词典
    
    为电极材料等建立词典映射
    """
    
    PAD_TOKEN = '<PAD>'
    UNK_TOKEN = '<UNK>'
    
    def __init__(self):
        self.anode_vocab = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.cathode_vocab = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        
        # 电化学模式
        self.mode_vocab = {'unknown': 0, 'CCE': 1, 'CPE': 2}
        
    def build_from_data_list(self, data_list: List[Data]):
        """从图数据列表构建词典"""
        anode_set = set()
        cathode_set = set()
        
        for data in data_list:
            # 电极
            if hasattr(data, 'anode') and data.anode:
                anode_set.add(str(data.anode).lower())
            if hasattr(data, 'cathode') and data.cathode:
                cathode_set.add(str(data.cathode).lower())
        
        # 构建词典
        for a in sorted(anode_set):
            if a not in self.anode_vocab:
                self.anode_vocab[a] = len(self.anode_vocab)
        
        for c in sorted(cathode_set):
            if c not in self.cathode_vocab:
                self.cathode_vocab[c] = len(self.cathode_vocab)
    
    def encode_electrode(self, anode: str, cathode: str) -> torch.Tensor:
        """编码电极为索引张量"""
        anode_idx = self.anode_vocab.get(
            str(anode).lower() if anode else '', 
            self.anode_vocab[self.UNK_TOKEN]
        )
        cathode_idx = self.cathode_vocab.get(
            str(cathode).lower() if cathode else '', 
            self.cathode_vocab[self.UNK_TOKEN]
        )
        return torch.tensor([anode_idx, cathode_idx], dtype=torch.long)
    
    def encode_mode(self, mode: str) -> torch.Tensor:
        """编码电化学模式"""
        idx = self.mode_vocab.get(mode, self.mode_vocab['unknown'])
        return torch.tensor([idx], dtype=torch.long)
    
    def get_vocab_sizes(self) -> Dict[str, int]:
        """获取各词典大小"""
        return {
            'anode': len(self.anode_vocab),
            'cathode': len(self.cathode_vocab),
            'mode': len(self.mode_vocab)
        }
    
    def save(self, path: str):
        """保存词典"""
        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f)
    
    @classmethod
    def load(cls, path: str) -> 'ContextVocab':
        """加载词典"""
        vocab = cls()
        with open(path, 'rb') as f:
            vocab.__dict__.update(pickle.load(f))
        return vocab


# ============================================================================
# 数据集封装
# ============================================================================

class ElectrosynthGraphDataset(InMemoryDataset):
    """
    电化学合成图数据集 v2.0
    
    继承自PyG的InMemoryDataset，包含:
    - x: 节点特征矩阵 (42维)
    - edge_index, edge_attr: 边信息 (7维)
    - core_indices: 核心原子的索引 (3或4个)
    - num_core_atoms: 核心原子数量
    - reagent_features: 试剂全局特征 (32维)
    - solvent_features: 溶剂全局特征 (32维)
    - catalyst_features: 催化剂全局特征 (32维)
    - electrolyte_features: 电解质全局特征 (32维)
    - echem_vector: 电化学数值参数 (4维)
    - electrode_indices: 电极类型索引 (2维)
    - mode_index: 电化学模式索引 (1维)
    - y: 产率 (归一化到0-1)
    """
    
    def __init__(
        self, 
        root: str,
        json_path: str = None,
        transform=None, 
        pre_transform=None,
        pre_filter=None,
        force_reload: bool = False
    ):
        self.json_path = json_path
        self.force_reload = force_reload
        self._vocab = None
        
        # 如果需要强制重新加载，在调用super().__init__之前删除缓存文件
        if force_reload:
            processed_file = os.path.join(root, 'processed', 'electrosynth_dataset_v2.pt')
            vocab_file = os.path.join(root, 'processed', 'vocab.pkl')
            if os.path.exists(processed_file):
                os.remove(processed_file)
                logger.info(f"已删除缓存文件: {processed_file}")
            if os.path.exists(vocab_file):
                os.remove(vocab_file)
                logger.info(f"已删除词典文件: {vocab_file}")
        
        # 在调用super().__init__之前，检查是否需要使用带时间戳的文件
        main_file = os.path.join(root, 'processed', 'electrosynth_dataset_v2.pt')
        if not os.path.exists(main_file) and not force_reload:
            # 如果主文件不存在，尝试查找最新的带时间戳文件
            processed_dir = os.path.join(root, 'processed')
            pattern = 'electrosynth_dataset_v2_*.pt'
            timestamped_files = list(Path(processed_dir).glob(pattern))
            if timestamped_files:
                # 按修改时间排序，使用最新的，并复制为主文件
                latest_file = max(timestamped_files, key=lambda p: p.stat().st_mtime)
                logger.info(f"主缓存文件不存在，使用最新副本: {latest_file.name}")
                import shutil
                shutil.copy2(str(latest_file), main_file)
                logger.info(f"已复制为: {main_file}")
        
        # PyG的InMemoryDataset会自动检查processed_paths并加载/处理
        super().__init__(root, transform, pre_transform, pre_filter)
        
        # 显示加载信息
        main_file = self.processed_paths[0]
        if os.path.exists(main_file):
            mtime = os.path.getmtime(main_file)
            mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"已加载缓存数据集: {main_file}")
            logger.info(f"缓存文件更新时间: {mtime_str}")
        else:
            logger.warning("缓存文件不存在，已自动重新处理数据")
        
        # 加载词典
        vocab_path = os.path.join(self.processed_dir, 'vocab.pkl')
        if os.path.exists(vocab_path):
            self._vocab = ContextVocab.load(vocab_path)
            mtime = os.path.getmtime(vocab_path)
            mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"已加载词典，更新时间: {mtime_str}")
        else:
            # 如果主词典不存在，尝试查找最新的带时间戳词典
            processed_dir = self.processed_dir
            pattern = 'vocab_*.pkl'
            timestamped_vocabs = list(Path(processed_dir).glob(pattern))
            if timestamped_vocabs:
                latest_vocab = max(timestamped_vocabs, key=lambda p: p.stat().st_mtime)
                logger.info(f"主词典文件不存在，使用最新副本: {latest_vocab.name}")
                self._vocab = ContextVocab.load(str(latest_vocab))
                # 复制为主词典文件
                import shutil
                shutil.copy2(str(latest_vocab), vocab_path)
                logger.info(f"已复制为: {vocab_path}")
    
    @property
    def raw_file_names(self) -> List[str]:
        return ['260114']  # 数据目录名
    
    @property
    def processed_file_names(self) -> List[str]:
        # 主缓存文件名（用于PyG的缓存机制）
        return ['electrosynth_dataset_v2.pt']
    
    def get_timestamped_filename(self, base_name: str) -> str:
        """生成带时间戳的文件名"""
        data_source = get_data_source_name(self.json_path) if self.json_path else 'unknown'
        timestamp = get_timestamp()
        name, ext = os.path.splitext(base_name)
        return f"{name}_{data_source}_{timestamp}{ext}"
    
    @property
    def vocab(self) -> ContextVocab:
        return self._vocab
    
    def download(self):
        pass
    
    def process(self):
        """处理原始数据"""
        # 配置日志
        log_path = os.path.join(self.root, 'logs', 'module2_dataset.log')
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(file_handler)
        
        logger.info("=" * 60)
        logger.info("Module 2: 数据集封装 (v2.0)")
        logger.info("=" * 60)
        
        # 确定数据路径
        if self.json_path:
            data_path = self.json_path
        else:
            data_path = os.path.join(self.raw_dir, self.raw_file_names[0])
        
        logger.info(f"数据路径: {data_path}")
        
        # 使用Module 1构建图数据
        graph_list = build_dataset_from_json(
            data_path, 
            log_path=os.path.join(self.root, 'logs', 'module1_graph_construction.log')
        )
        
        logger.info(f"构建的图数量: {len(graph_list)}")
        
        if len(graph_list) == 0:
            logger.error("没有成功构建任何图数据!")
            return
        
        # 构建词典
        logger.info("构建词典...")
        vocab = ContextVocab()
        vocab.build_from_data_list(graph_list)
        self._vocab = vocab
        
        vocab_sizes = vocab.get_vocab_sizes()
        logger.info("词典大小:")
        for name, size in vocab_sizes.items():
            logger.info(f"  {name}: {size}")
        
        # 为每个图添加编码后的环境特征
        logger.info("编码环境特征...")
        processed_list = []
        
        for data in tqdm(graph_list, desc="编码环境特征"):
            # 编码电极
            anode = data.anode if hasattr(data, 'anode') else ''
            cathode = data.cathode if hasattr(data, 'cathode') else ''
            data.electrode_indices = vocab.encode_electrode(anode, cathode)
            
            # 编码电化学模式
            mode = data.echem_mode if hasattr(data, 'echem_mode') else 'unknown'
            data.mode_index = vocab.encode_mode(mode)
            
            # 应用预处理变换
            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)
            
            processed_list.append(data)
        
        # 保存词典
        vocab_path = os.path.join(self.processed_dir, 'vocab.pkl')
        vocab.save(vocab_path)
        logger.info(f"词典已保存: {vocab_path}")
        
        # 保存带时间戳的词典副本
        vocab_timestamped = self.get_timestamped_filename('vocab.pkl')
        vocab_timestamped_path = os.path.join(self.processed_dir, vocab_timestamped)
        vocab.save(vocab_timestamped_path)
        logger.info(f"词典副本已保存: {vocab_timestamped}")
        
        # 保存处理后的数据（主文件，用于缓存）
        main_file = self.processed_paths[0]
        self.save(processed_list, main_file)
        logger.info(f"数据集已保存: {main_file}")
        
        # 保存带时间戳的数据集副本
        dataset_timestamped = self.get_timestamped_filename('electrosynth_dataset_v2.pt')
        dataset_timestamped_path = os.path.join(self.processed_dir, dataset_timestamped)
        self.save(processed_list, dataset_timestamped_path)
        logger.info(f"数据集副本已保存: {dataset_timestamped}")
        
        # 统计信息
        logger.info("-" * 40)
        logger.info("数据集统计:")
        logger.info(f"  总样本数: {len(processed_list)}")
        
        if processed_list:
            sample = processed_list[0]
            logger.info(f"  节点特征维度: {sample.x.size(1)}")
            logger.info(f"  边特征维度: {sample.edge_attr.size(1) if sample.edge_attr.size(0) > 0 else 0}")
            logger.info(f"  试剂特征维度: {sample.reagent_features.size(0)}")
            logger.info(f"  溶剂特征维度: {sample.solvent_features.size(0)}")
            logger.info(f"  催化剂特征维度: {sample.catalyst_features.size(0)}")
            logger.info(f"  电解质特征维度: {sample.electrolyte_features.size(0)}")
            logger.info(f"  电化学参数维度: {sample.echem_vector.size(0)}")
            
            # 核心原子统计
            core_3 = sum(1 for d in processed_list if d.num_core_atoms == 3)
            core_4 = sum(1 for d in processed_list if d.num_core_atoms == 4)
            logger.info(f"  3核心原子样本: {core_3}")
            logger.info(f"  4核心原子样本: {core_4}")
        
        # 产率分布
        yields = [d.y.item() for d in processed_list]
        logger.info(f"  产率范围: [{min(yields)*100:.1f}%, {max(yields)*100:.1f}%]")
        logger.info(f"  产率均值: {sum(yields)/len(yields)*100:.1f}%")
        
        logger.info("=" * 60)
        logger.info("Module 2 完成!")
        logger.info("=" * 60)


def create_dataset(
    root: str = '.',
    json_path: str = 'data/260114',
    force_reload: bool = False,
    auto_backup: bool = True
) -> ElectrosynthGraphDataset:
    """
    创建数据集的便捷函数
    
    Args:
        root: 项目根目录
        json_path: JSON数据路径
        force_reload: 是否强制重新处理数据
        auto_backup: 是否自动备份现有数据（默认True）
    """
    # 确保处理目录存在
    processed_dir = os.path.join(root, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # 如果需要强制重新加载
    if force_reload:
        processed_file = os.path.join(processed_dir, 'electrosynth_dataset_v2.pt')
        vocab_file = os.path.join(processed_dir, 'vocab.pkl')
        
        # 自动备份现有文件
        if auto_backup and (os.path.exists(processed_file) or os.path.exists(vocab_file)):
            data_source = get_data_source_name(json_path)
            logger.info(f"数据源: {data_source}")
            logger.info("正在备份现有数据...")
            backed_up = backup_existing_files(processed_dir)
            if backed_up:
                logger.info(f"已备份 {len(backed_up)} 个文件")
        
        # 删除缓存文件
        if os.path.exists(processed_file):
            os.remove(processed_file)
            logger.info(f"已删除缓存文件: {processed_file}")
        if os.path.exists(vocab_file):
            os.remove(vocab_file)
            logger.info(f"已删除词典文件: {vocab_file}")
    
    dataset = ElectrosynthGraphDataset(
        root=root,
        json_path=json_path,
        force_reload=force_reload
    )
    
    return dataset


def get_data_stats(dataset: ElectrosynthGraphDataset) -> Dict[str, Any]:
    """获取数据集统计信息"""
    yields = [d.y.item() for d in dataset]
    num_nodes = [d.x.size(0) for d in dataset]
    num_edges = [d.edge_index.size(1) for d in dataset]
    core_atoms = [d.num_core_atoms for d in dataset]
    
    return {
        'num_samples': len(dataset),
        'yield_mean': sum(yields) / len(yields),
        'yield_std': (sum((y - sum(yields)/len(yields))**2 for y in yields) / len(yields)) ** 0.5,
        'yield_min': min(yields),
        'yield_max': max(yields),
        'avg_nodes': sum(num_nodes) / len(num_nodes),
        'avg_edges': sum(num_edges) / len(num_edges),
        'core_3_count': sum(1 for c in core_atoms if c == 3),
        'core_4_count': sum(1 for c in core_atoms if c == 4),
        'vocab_sizes': dataset.vocab.get_vocab_sizes() if dataset.vocab else {}
    }


# ============================================================================
# 测试入口
# ============================================================================

if __name__ == "__main__":
    import sys
    
    root = '.'
    json_path = 'data/260114'
    
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
    
    # 创建数据集
    dataset = create_dataset(root, json_path, force_reload=True)
    
    print("\n" + "=" * 50)
    print("数据集信息:")
    print(f"  样本数: {len(dataset)}")
    
    if dataset.vocab:
        print("\n词典大小:")
        for name, size in dataset.vocab.get_vocab_sizes().items():
            print(f"  {name}: {size}")
    
    # 显示样例
    sample = dataset[0]
    print("\n样例数据:")
    print(f"  节点特征形状: {sample.x.shape}")
    print(f"  边索引形状: {sample.edge_index.shape}")
    print(f"  核心原子数: {sample.num_core_atoms}")
    print(f"  核心原子索引: {sample.core_indices.tolist()}")
    print(f"  试剂特征形状: {sample.reagent_features.shape}")
    print(f"  溶剂特征形状: {sample.solvent_features.shape}")
    print(f"  催化剂特征形状: {sample.catalyst_features.shape}")
    print(f"  电解质特征形状: {sample.electrolyte_features.shape}")
    print(f"  电极索引: {sample.electrode_indices.tolist()}")
    print(f"  产率: {sample.y.item()*100:.1f}%")
