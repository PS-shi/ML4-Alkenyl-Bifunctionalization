"""
=============================================================================
Module 1: 图数据构建与核心索引锚定 (Graph Construction) - v2.1
=============================================================================
更新日志 (2026-01-14):
- v2.1: 修复核心原子提取逻辑，排除烯烃原有连接
- 支持多JSON文件加载 (260114数据目录)
- 使用alkene_info提取核心原子，正确识别新形成的键
- 只保留missing_atoms=0的有效映射反应
- 添加分子全局特征提取功能 (用于reagent/solvent/catalyst/electrolyte)

主要功能:
1. 遍历多个JSON文件，解析每个反应
2. 为分子中所有原子提取特征
3. 提取边特征
4. 从反应物中识别烯烃原有连接，正确计算新形成的键
5. 提取分子的全局特征
"""

import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from collections import defaultdict
from dataclasses import dataclass, field
import glob

import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem import MACCSkeys
from tqdm import tqdm

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# 原子特征编码器
# ============================================================================

ATOM_LIST = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'Si', 
             'Se', 'Te', 'B', 'Ge', 'H', 'Unknown']

HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.UNSPECIFIED
]

FORMAL_CHARGE_LIST = [-2, -1, 0, 1, 2]
NUM_H_LIST = [0, 1, 2, 3, 4]
DEGREE_LIST = [0, 1, 2, 3, 4, 5, 6]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC
]


def one_hot_encode(value, vocab_list):
    """创建one-hot编码"""
    encoding = [0] * len(vocab_list)
    try:
        idx = vocab_list.index(value)
        encoding[idx] = 1
    except ValueError:
        encoding[-1] = 1
    return encoding


def get_atom_features(atom) -> List[float]:
    """
    提取单个原子的特征向量 (42维)
    """
    features = []
    
    # 原子类型 (16维)
    features.extend(one_hot_encode(atom.GetSymbol(), ATOM_LIST))
    # 原子度数 (7维)
    features.extend(one_hot_encode(atom.GetDegree(), DEGREE_LIST))
    # 形式电荷 (5维)
    features.extend(one_hot_encode(atom.GetFormalCharge(), FORMAL_CHARGE_LIST))
    # 杂化类型 (6维)
    features.extend(one_hot_encode(atom.GetHybridization(), HYBRIDIZATION_LIST))
    # 芳香性 (1维)
    features.append(1.0 if atom.GetIsAromatic() else 0.0)
    # 是否在环内 (1维)
    features.append(1.0 if atom.IsInRing() else 0.0)
    # 总氢原子数 (5维)
    features.extend(one_hot_encode(atom.GetTotalNumHs(), NUM_H_LIST))
    # 原子质量 (归一化, 1维)
    features.append(atom.GetMass() / 100.0)
    
    return features


def get_bond_features(bond) -> List[float]:
    """
    提取键特征 (7维)
    """
    features = []
    features.extend(one_hot_encode(bond.GetBondType(), BOND_TYPES))
    features.append(1.0 if bond.GetIsConjugated() else 0.0)
    features.append(1.0 if bond.IsInRing() else 0.0)
    features.append(1.0 if bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0)
    return features


# ============================================================================
# 分子全局特征提取器
# ============================================================================

def is_valid_smiles(smiles: str) -> bool:
    """
    快速验证字符串是否可能是有效的SMILES
    
    过滤掉明显不是SMILES的字符串(如名称, 描述性文本等)
    """
    if not smiles or not isinstance(smiles, str):
        return False
    
    smiles = smiles.strip()
    
    # 空字符串
    if not smiles or smiles.lower() in ['null', 'none', '']:
        return False
    
    # 单个字符(除非是有效的单原子SMILES)
    if len(smiles) == 1:
        # 单个字符通常不是有效的SMILES(除了极少数情况)
        return False
    
    # 包含常见非SMILES关键词(名称, 描述等)
    invalid_keywords = [
        'tetrabutylammonium', 'polysorbate', 'aqueous', 'ionic', 
        'recyclable', 'phosphate', 'null', 'none', 'unknown',
        'tetraethylammonium', 'triethylamine', 'tba', 'tea',
        'bu4nbf4', 'liclo4', 'nabr', 'nacl', 'kbr', 'ki'
    ]
    smiles_lower = smiles.lower()
    for keyword in invalid_keywords:
        # 完全匹配或作为独立单词
        if smiles_lower == keyword or f' {keyword} ' in f' {smiles_lower} ':
            return False
    
    # 如果只包含单个特殊符号，不是SMILES
    single_chars = ['(', ')', '[', ']', '=', '#', '+', '-', '.', ',', '/', '\\']
    if len(smiles) == 1 and smiles in single_chars:
        return False
    
    # 检查是否包含至少一个字母(SMILES通常包含元素符号)
    # 但离子对可能只包含方括号和符号, 所以放宽条件
    has_letter_or_bracket = any(c.isalpha() or c in '[]' for c in smiles)
    if not has_letter_or_bracket:
        return False
    
    # 如果只包含方括号和符号, 可能是离子, 允许通过
    # 如果包含字母, 更可能是有效的SMILES
    return True


def clean_smiles(smiles: str) -> Optional[str]:
    """
    清理SMILES字符串
    
    移除常见的无效字符和格式问题
    注意: 对于离子对SMILES(如"[Na+].[I-]"), 保留完整字符串
    """
    if not smiles:
        return None
    
    smiles = str(smiles).strip()
    
    # 移除末尾的逗号, 分号等
    smiles = smiles.rstrip(',;')
    
    # 对于包含.的SMILES, 需要判断:
    # 1. 如果是离子对格式(如"[Na+].[I-]"), 保留完整字符串
    # 2. 如果是多个分子的SMILES, 可能需要分割, 但这里我们保留完整字符串
    #    (因为RDKit可以解析用.分隔的多个分子)
    
    # 检查是否是离子对格式(包含方括号的电荷)
    if '.' in smiles:
        # 如果包含方括号和电荷符号, 可能是离子对, 保留完整
        if '[' in smiles and ('+' in smiles or '-' in smiles):
            # 可能是离子对, 保留完整
            pass
        # 否则, 如果第一个部分看起来像SMILES, 可以只取第一部分
        # 但为了安全, 我们保留完整字符串, 让RDKit处理
    
    return smiles if smiles else None


def get_molecule_global_features(smiles: str, feature_dim: int = 32) -> Optional[np.ndarray]:
    """
    提取分子的全局特征向量 (32维)
    
    改进版: 添加SMILES验证和清理, 静默处理错误
    """
    # 快速验证
    if not is_valid_smiles(smiles):
        return np.zeros(feature_dim, dtype=np.float32)
    
    # 清理SMILES
    cleaned_smiles = clean_smiles(smiles)
    if not cleaned_smiles:
        return np.zeros(feature_dim, dtype=np.float32)
    
    try:
        # 使用RDKit的静默模式解析(不打印警告)
        from rdkit import rdBase
        import logging
        
        # 保存当前日志级别
        rdkit_logger = logging.getLogger('rdApp')
        old_level = rdkit_logger.level
        
        # 临时禁用RDKit警告
        rdkit_logger.setLevel(logging.ERROR)
        rdBase.DisableLog('rdApp.*')
        
        try:
            mol = Chem.MolFromSmiles(cleaned_smiles)
        finally:
            # 恢复日志设置
            rdBase.EnableLog('rdApp.*')
            rdkit_logger.setLevel(old_level)
        
        if mol is None:
            return np.zeros(feature_dim, dtype=np.float32)
        
        features = []
        
        # 基础描述符 (8维)
        features.append(mol.GetNumAtoms() / 50.0)
        features.append(mol.GetNumBonds() / 50.0)
        features.append(mol.GetNumHeavyAtoms() / 50.0)
        features.append(Descriptors.MolWt(mol) / 500.0)
        features.append(Descriptors.MolLogP(mol) / 10.0)
        features.append(Descriptors.TPSA(mol) / 200.0)
        features.append(Descriptors.NumHDonors(mol) / 10.0)
        features.append(Descriptors.NumHAcceptors(mol) / 10.0)
        
        # 环特征 (4维)
        features.append(rdMolDescriptors.CalcNumRings(mol) / 5.0)
        features.append(rdMolDescriptors.CalcNumAromaticRings(mol) / 5.0)
        features.append(rdMolDescriptors.CalcNumAliphaticRings(mol) / 5.0)
        features.append(rdMolDescriptors.CalcNumHeterocycles(mol) / 5.0)
        
        # 原子计数特征 (8维)
        atom_counts = defaultdict(int)
        for atom in mol.GetAtoms():
            atom_counts[atom.GetSymbol()] += 1
        
        features.append(atom_counts.get('C', 0) / 30.0)
        features.append(atom_counts.get('N', 0) / 10.0)
        features.append(atom_counts.get('O', 0) / 10.0)
        features.append(atom_counts.get('S', 0) / 5.0)
        features.append(atom_counts.get('F', 0) / 10.0)
        features.append(atom_counts.get('Cl', 0) / 5.0)
        features.append(atom_counts.get('Br', 0) / 3.0)
        features.append(atom_counts.get('I', 0) / 3.0)
        
        # 电荷特征 (4维)
        total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        pos_charges = sum(1 for atom in mol.GetAtoms() if atom.GetFormalCharge() > 0)
        neg_charges = sum(1 for atom in mol.GetAtoms() if atom.GetFormalCharge() < 0)
        features.append(total_charge / 5.0)
        features.append(pos_charges / 3.0)
        features.append(neg_charges / 3.0)
        features.append(1.0 if total_charge != 0 else 0.0)
        
        # 键类型特征 (4维)
        single_bonds = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.rdchem.BondType.SINGLE)
        double_bonds = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.rdchem.BondType.DOUBLE)
        triple_bonds = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.rdchem.BondType.TRIPLE)
        aromatic_bonds = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.rdchem.BondType.AROMATIC)
        features.append(single_bonds / 50.0)
        features.append(double_bonds / 10.0)
        features.append(triple_bonds / 5.0)
        features.append(aromatic_bonds / 20.0)
        
        # 电化学相关特征 (4维)
        features.append(Descriptors.NumRadicalElectrons(mol) / 2.0)
        features.append(rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0)
        features.append(Descriptors.FractionCSP3(mol))
        features.append(1.0 if any(atom.GetSymbol() in ['Na', 'K', 'Li', 'Mg', 'Ca', 'Fe', 'Co', 'Cu', 'Zn'] 
                                   for atom in mol.GetAtoms()) else 0.0)
        
        features = np.array(features, dtype=np.float32)
        
        if len(features) < feature_dim:
            features = np.pad(features, (0, feature_dim - len(features)), mode='constant')
        elif len(features) > feature_dim:
            features = features[:feature_dim]
        
        features = np.clip(features, -5.0, 5.0)
        return features
        
    except Exception:
        # 静默处理错误, 不打印警告
        return np.zeros(feature_dim, dtype=np.float32)


def get_combined_molecule_features(smiles_list, feature_dim: int = 32) -> np.ndarray:
    """
    对多个分子的特征进行聚合(取平均)
    
    Args:
        smiles_list: 可以是列表, 字符串或None
        feature_dim: 特征维度
    """
    if not smiles_list:
        return np.zeros(feature_dim, dtype=np.float32)
    
    # 确保是列表格式
    if isinstance(smiles_list, str):
        # 如果是字符串, 尝试按.分割(可能是多个SMILES)
        if '.' in smiles_list:
            # 检查是否是有效的多SMILES格式(如"[Na+].[I-]")
            # 如果是, 保留整个字符串; 否则分割
            if smiles_list.startswith('[') or any(c.isupper() for c in smiles_list[:3]):
                # 看起来像有效的SMILES, 不分割
                smiles_list = [smiles_list]
            else:
                # 可能是多个SMILES, 分割
                smiles_list = [s.strip() for s in smiles_list.split('.') if s.strip()]
        else:
            smiles_list = [smiles_list]
    elif not isinstance(smiles_list, (list, tuple)):
        # 其他类型, 转为列表
        smiles_list = [str(smiles_list)]
    
    if not smiles_list:
        return np.zeros(feature_dim, dtype=np.float32)
    
    features_list = []
    for smiles in smiles_list:
        # 确保是字符串类型
        if not isinstance(smiles, str):
            smiles = str(smiles) if smiles is not None else ''
        
        if smiles and smiles.strip():
            feat = get_molecule_global_features(smiles, feature_dim)
            if feat is not None:
                features_list.append(feat)
    
    if not features_list:
        return np.zeros(feature_dim, dtype=np.float32)
    
    return np.mean(features_list, axis=0).astype(np.float32)


# ============================================================================
# 电化学参数提取器
# ============================================================================

@dataclass
class ElectrochemParams:
    """电化学参数数据类"""
    current: Optional[float] = None
    current_density: Optional[float] = None
    potential: Optional[float] = None
    charge: Optional[float] = None
    mode: str = "unknown"
    anode: str = "unknown"
    cathode: str = "unknown"
    electrolyte_smiles: str = ""
    
    def to_vector(self) -> List[float]:
        return [
            self.current / 100.0 if self.current else 0.0,
            self.current_density / 100.0 if self.current_density else 0.0,
            self.potential / 5.0 if self.potential else 0.0,
            self.charge / 10.0 if self.charge else 0.0,
        ]


def extract_electrochem_from_data(params_dict: Dict, notes: str = "") -> ElectrochemParams:
    """从electrochemistry_params和NOTES中提取电化学参数"""
    echem = ElectrochemParams()
    
    if params_dict:
        echem.mode = params_dict.get('mode', 'unknown') or 'unknown'
        echem.anode = params_dict.get('anode', 'unknown') or 'unknown'
        echem.cathode = params_dict.get('cathode', 'unknown') or 'unknown'
        echem.electrolyte_smiles = params_dict.get('electrolyte', '') or ''
        
        current_density = params_dict.get('current_density')
        if current_density:
            match = re.search(r'([\d.]+)\s*mA/cm', str(current_density))
            if match:
                echem.current_density = float(match.group(1))
        
        current = params_dict.get('current')
        if current:
            match = re.search(r'([\d.]+)\s*mA', str(current))
            if match:
                echem.current = float(match.group(1))
        
        potential = params_dict.get('potential')
        if potential:
            match = re.search(r'([+-]?[\d.]+)\s*V', str(potential))
            if match:
                echem.potential = float(match.group(1))
        
        charge = params_dict.get('charge')
        if charge:
            match = re.search(r'([\d.]+)\s*F', str(charge))
            if match:
                echem.charge = float(match.group(1))
    
    if notes:
        notes = str(notes)
        if echem.current_density is None:
            match = re.search(r'(\d+(?:\.\d+)?)\s*mA/cm[²2]?', notes, re.IGNORECASE)
            if match:
                echem.current_density = float(match.group(1))
        if echem.current is None:
            match = re.search(r'(\d+(?:\.\d+)?)\s*mA(?!\s*/)', notes, re.IGNORECASE)
            if match:
                echem.current = float(match.group(1))
        if echem.potential is None:
            match = re.search(r'([+-]?\d+(?:\.\d+)?)\s*V(?:\s|,|$)', notes, re.IGNORECASE)
            if match:
                echem.potential = float(match.group(1))
    
    return echem


# ============================================================================
# 核心原子提取(关键更新: 排除烯烃原有连接)
# ============================================================================

def get_original_alkene_connections(
    mapped_smiles: str, 
    alkene_atoms: List[int]
) -> Tuple[Dict[int, Set[int]], Optional[str]]:
    """
    获取烯烃碳原子在反应物中的原有连接
    
    Args:
        mapped_smiles: 带原子映射的完整反应SMILES (反应物>>产物)
        alkene_atoms: [c1_map, c2_map] 烯烃的两个碳的atom map编号
        
    Returns:
        ({c1_map: {原有连接的map编号}, c2_map: {...}}, error_message)
    """
    if '>>' not in mapped_smiles or len(alkene_atoms) != 2:
        return {alkene_atoms[0]: set(), alkene_atoms[1]: set()}, "invalid_smiles_format"
    
    c1_map, c2_map = alkene_atoms
    original_connections = {c1_map: set(), c2_map: set()}
    
    # 分离反应物
    reactants_smiles = mapped_smiles.split('>>')[0]
    
    # 遍历每个反应物分子
    for mol_smiles in reactants_smiles.split('.'):
        mol = Chem.MolFromSmiles(mol_smiles)
        if mol is None:
            continue
        
        # 建立map_num到atom的映射
        map_to_atom = {}
        for atom in mol.GetAtoms():
            map_num = atom.GetAtomMapNum()
            if map_num > 0:
                map_to_atom[map_num] = atom
        
        # 检查这个分子是否同时包含两个烯烃碳
        if c1_map in map_to_atom and c2_map in map_to_atom:
            c1_atom = map_to_atom[c1_map]
            c2_atom = map_to_atom[c2_map]
            
            # 检查C1和C2之间是否有双键(确认这是烯烃)
            bond = mol.GetBondBetweenAtoms(c1_atom.GetIdx(), c2_atom.GetIdx())
            if bond is None:
                continue  # 不在同一分子中直接相连
            
            # 获取C1的邻居(排除C2和H)
            for neighbor in c1_atom.GetNeighbors():
                neighbor_map = neighbor.GetAtomMapNum()
                if neighbor_map > 0 and neighbor_map != c2_map:
                    original_connections[c1_map].add(neighbor_map)
            
            # 获取C2的邻居(排除C1和H)
            for neighbor in c2_atom.GetNeighbors():
                neighbor_map = neighbor.GetAtomMapNum()
                if neighbor_map > 0 and neighbor_map != c1_map:
                    original_connections[c2_map].add(neighbor_map)
            
            return original_connections, None  # 成功找到
    
    # 如果没找到包含两个烯烃碳的分子, 可能是分子间反应
    return original_connections, "alkene_not_found_in_single_molecule"


def analyze_core_atoms(
    mapped_smiles: str,
    alkene_info: Dict
) -> Dict[str, Any]:
    """
    分析核心原子, 返回详细信息
    
    Returns:
        {
            'is_valid': bool,
            'num_core_atoms': int,
            'core_map_nums': set,
            'new_connections_c1': set,
            'new_connections_c2': set,
            'original_connections_c1': set,
            'original_connections_c2': set,
            'error': str or None
        }
    """
    result = {
        'is_valid': False,
        'num_core_atoms': 0,
        'core_map_nums': set(),
        'new_connections_c1': set(),
        'new_connections_c2': set(),
        'original_connections_c1': set(),
        'original_connections_c2': set(),
        'error': None
    }
    
    if not alkene_info:
        result['error'] = 'no_alkene_info'
        return result
    
    alkene_atoms = alkene_info.get('alkene_atoms', [])
    connections_c1 = set(alkene_info.get('connections_c1', []))
    connections_c2 = set(alkene_info.get('connections_c2', []))
    
    if len(alkene_atoms) != 2:
        result['error'] = 'invalid_alkene_atoms'
        return result
    
    c1_map, c2_map = alkene_atoms
    
    # 获取原有连接
    original_connections, error = get_original_alkene_connections(mapped_smiles, alkene_atoms)
    
    if error:
        result['error'] = error
        # 即使有错误, 也尝试继续处理
    
    result['original_connections_c1'] = original_connections.get(c1_map, set())
    result['original_connections_c2'] = original_connections.get(c2_map, set())
    
    # 计算新形成的连接(排除原有连接)
    new_connections_c1 = connections_c1 - result['original_connections_c1']
    new_connections_c2 = connections_c2 - result['original_connections_c2']
    
    result['new_connections_c1'] = new_connections_c1
    result['new_connections_c2'] = new_connections_c2
    
    # 核心原子 = 烯烃的两个碳 + 新连接的原子
    core_map_nums = {c1_map, c2_map} | new_connections_c1 | new_connections_c2
    result['core_map_nums'] = core_map_nums
    result['num_core_atoms'] = len(core_map_nums)
    
    # 验证是否为有效的双官能化
    # 4核心原子: 标准双官能化 (C1-X, C2-Y)
    # 3核心原子: 形成3元环 (一个原子同时连接C1和C2)
    if result['num_core_atoms'] in [3, 4]:
        result['is_valid'] = True
    else:
        if result['num_core_atoms'] < 3:
            result['error'] = f'too_few_core_atoms_{result["num_core_atoms"]}'
        else:
            result['error'] = f'too_many_core_atoms_{result["num_core_atoms"]}'
    
    return result


# ============================================================================
# 分子图构建器
# ============================================================================

class MolecularGraphBuilder:
    """分子图构建器 v2.1"""
    
    def __init__(self, add_self_loops: bool = True):
        self.add_self_loops = add_self_loops
        self.atom_feature_dim = 42
        self.edge_feature_dim = 7
        self.mol_feature_dim = 32
        
    def smiles_to_graph(self, smiles: str) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Chem.Mol]]:
        """将SMILES转换为图数据"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
            
        mol = Chem.AddHs(mol)
        try:
            AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=100)
        except:
            pass
        mol = Chem.RemoveHs(mol)
        
        num_atoms = mol.GetNumAtoms()
        
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(get_atom_features(atom))
        node_features = torch.tensor(node_features, dtype=torch.float)
        
        edge_indices = []
        edge_features = []
        
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            bond_feat = get_bond_features(bond)
            edge_indices.extend([[i, j], [j, i]])
            edge_features.extend([bond_feat, bond_feat])
        
        if len(edge_indices) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, self.edge_feature_dim), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)
        
        return node_features, edge_index, edge_attr, mol
    
    def extract_core_indices_from_alkene_info(
        self,
        mapped_smiles: str,
        alkene_info: Dict
    ) -> Tuple[Optional[List[int]], Dict[str, Any]]:
        """
        从alkene_info中提取核心原子的索引(修复版)
        
        Returns:
            (core_indices列表, 分析详情)
        """
        # 分析核心原子
        analysis = analyze_core_atoms(mapped_smiles, alkene_info)
        
        if not analysis['is_valid']:
            return None, analysis
        
        # 解析产物SMILES, 建立map_num到idx的映射
        if '>>' not in mapped_smiles:
            analysis['error'] = 'no_product_in_smiles'
            return None, analysis
        
        product_smiles = mapped_smiles.split('>>')[-1]
        mol = Chem.MolFromSmiles(product_smiles)
        if mol is None:
            analysis['error'] = 'product_parse_failed'
            return None, analysis
        
        map_to_idx = {}
        for atom in mol.GetAtoms():
            map_num = atom.GetAtomMapNum()
            if map_num > 0:
                map_to_idx[map_num] = atom.GetIdx()
        
        # 提取核心原子索引
        core_indices = []
        for map_num in sorted(analysis['core_map_nums']):
            if map_num in map_to_idx:
                core_indices.append(map_to_idx[map_num])
            else:
                analysis['error'] = f'core_atom_map_{map_num}_not_in_product'
                return None, analysis
        
        return core_indices, analysis
    
    def build_reaction_graph(self, reaction_data: Dict) -> Optional[Data]:
        """为单个反应构建PyG Data对象"""
        # 检查原子映射是否有效
        mapping_result = reaction_data.get('mapping_result', {})
        if mapping_result.get('missing_atoms', -1) != 0:
            return None
        
        mapped_smiles = mapping_result.get('mapped_smiles')
        if not mapped_smiles:
            return None
        
        alkene_info = reaction_data.get('alkene_info', {})
        if not alkene_info:
            return None
        
        products = reaction_data.get('products', {})
        product_smiles_list = products.get('smiles', [])
        if not product_smiles_list:
            return None
        
        product_smiles = product_smiles_list[0]
        
        # 构建分子图
        graph_result = self.smiles_to_graph(product_smiles)
        if graph_result is None:
            return None
            
        node_features, edge_index, edge_attr, mol = graph_result
        
        # 提取核心原子索引
        core_indices, analysis = self.extract_core_indices_from_alkene_info(mapped_smiles, alkene_info)
        if core_indices is None:
            return None
        
        # 验证核心索引在有效范围内
        num_nodes = node_features.size(0)
        for idx in core_indices:
            if idx >= num_nodes:
                return None
        
        # 填充到4个
        core_indices_padded = core_indices + [-1] * (4 - len(core_indices))
        core_indices_tensor = torch.tensor(core_indices_padded[:4], dtype=torch.long)
        num_core_atoms = len(core_indices)
        
        # 创建核心掩码
        core_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for idx in core_indices:
            if 0 <= idx < num_nodes:
                core_mask[idx] = True
        
        # 提取产率
        yield_value = 0.0
        yield_str = reaction_data.get('productYIELD') or products.get('yield', '0')
        try:
            yield_value = float(yield_str) / 100.0
            yield_value = max(0.0, min(1.0, yield_value))
        except (ValueError, TypeError):
            pass
        
        # 提取电化学参数
        echem_params = reaction_data.get('electrochemistry_params', {})
        notes = reaction_data.get('metadata', {}).get('NOTES', '')
        echem = extract_electrochem_from_data(echem_params, notes)
        
        # 提取分子全局特征
        # 确保获取的是列表格式
        reagents = reaction_data.get('reagents', {})
        if isinstance(reagents, dict):
            reagents = reagents.get('smiles', [])
        else:
            reagents = []
        
        solvents = reaction_data.get('solvents', {})
        if isinstance(solvents, dict):
            solvents = solvents.get('smiles', [])
        else:
            solvents = []
        
        catalysts = reaction_data.get('catalysts', {})
        if isinstance(catalysts, dict):
            catalysts = catalysts.get('smiles', [])
        else:
            catalysts = []
        
        reagent_features = get_combined_molecule_features(reagents, self.mol_feature_dim)
        solvent_features = get_combined_molecule_features(solvents, self.mol_feature_dim)
        catalyst_features = get_combined_molecule_features(catalysts, self.mol_feature_dim)
        
        # 电解质可能是字符串或列表
        electrolyte_smiles = echem.electrolyte_smiles
        if isinstance(electrolyte_smiles, list):
            # 如果是列表, 使用组合函数
            electrolyte_features = get_combined_molecule_features(electrolyte_smiles, self.mol_feature_dim)
        else:
            # 如果是字符串, 直接使用
            electrolyte_features = get_molecule_global_features(electrolyte_smiles, self.mol_feature_dim)
        
        if electrolyte_features is None:
            electrolyte_features = np.zeros(self.mol_feature_dim, dtype=np.float32)
        
        # 创建PyG Data对象
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            core_indices=core_indices_tensor,
            core_mask=core_mask,
            num_core_atoms=num_core_atoms,
            y=torch.tensor([yield_value], dtype=torch.float),
            echem_vector=torch.tensor(echem.to_vector(), dtype=torch.float),
            echem_mode=echem.mode,
            anode=echem.anode,
            cathode=echem.cathode,
            reagent_features=torch.tensor(reagent_features, dtype=torch.float),
            solvent_features=torch.tensor(solvent_features, dtype=torch.float),
            catalyst_features=torch.tensor(catalyst_features, dtype=torch.float),
            electrolyte_features=torch.tensor(electrolyte_features, dtype=torch.float),
            reaction_index=str(reaction_data.get('reaction_index', '')),
            product_smiles=product_smiles,
            solvent_smiles=solvents if solvents else [''],
            reagent_smiles=reagents if reagents else [''],
            reactant_smiles=reaction_data.get('reactants', {}).get('smiles', []),
        )
        
        return data


def load_all_json_files(data_dir: str) -> List[Dict]:
    """加载目录下所有JSON文件中的反应数据"""
    all_reactions = []
    
    json_pattern = str(Path(data_dir) / "*.json")
    json_files = sorted(glob.glob(json_pattern))
    
    if not json_files:
        logger.warning(f"在 {data_dir} 中未找到JSON文件")
        return []
    
    logger.info(f"找到 {len(json_files)} 个JSON文件")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            reactions = data.get('reactions', [])
            logger.info(f"  {Path(json_file).name}: {len(reactions)} 个反应")
            all_reactions.extend(reactions)
            
        except Exception as e:
            logger.error(f"加载 {json_file} 失败: {e}")
    
    logger.info(f"总计加载 {len(all_reactions)} 个反应")
    return all_reactions


def build_dataset_from_json(
    json_path: Union[str, Path],
    log_path: str = 'logs/module1_graph_construction.log'
) -> List[Data]:
    """从JSON文件或目录构建完整的图数据集"""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info("=" * 60)
    logger.info("Module 1: 图数据构建 (v2.1 - 修复核心原子提取)")
    logger.info("=" * 60)
    
    json_path = Path(json_path)
    
    if json_path.is_dir():
        logger.info(f"从目录加载数据: {json_path}")
        reactions = load_all_json_files(str(json_path))
    elif json_path.is_file():
        logger.info(f"从文件加载数据: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        reactions = data.get('reactions', [])
    else:
        logger.error(f"路径不存在: {json_path}")
        return []
    
    total_reactions = len(reactions)
    logger.info(f"总反应数: {total_reactions}")
    
    builder = MolecularGraphBuilder()
    graph_list = []
    
    # 统计
    stats = {
        'missing_atoms_fail': 0,
        'core_atoms_3': 0,
        'core_atoms_4': 0,
        'other_core_atoms': 0,
        'graph_build_fail': 0,
        'success': 0
    }
    
    yield_distribution = defaultdict(int)
    
    for reaction in tqdm(reactions, desc="构建分子图"):
        mapping_result = reaction.get('mapping_result', {})
        if mapping_result.get('missing_atoms', -1) != 0:
            stats['missing_atoms_fail'] += 1
            continue
        
        graph_data = builder.build_reaction_graph(reaction)
        
        if graph_data is not None:
            graph_list.append(graph_data)
            stats['success'] += 1
            
            if graph_data.num_core_atoms == 3:
                stats['core_atoms_3'] += 1
            elif graph_data.num_core_atoms == 4:
                stats['core_atoms_4'] += 1
            
            yield_bucket = int(graph_data.y.item() * 10) * 10
            yield_distribution[yield_bucket] += 1
        else:
            stats['graph_build_fail'] += 1
    
    logger.info("-" * 40)
    logger.info("数据构建统计:")
    logger.info(f"  总反应数: {total_reactions}")
    logger.info(f"  missing_atoms != 0: {stats['missing_atoms_fail']}")
    logger.info(f"  图构建失败: {stats['graph_build_fail']}")
    logger.info(f"  成功构建: {stats['success']}")
    logger.info(f"    - 3核心原子: {stats['core_atoms_3']}")
    logger.info(f"    - 4核心原子: {stats['core_atoms_4']}")
    
    logger.info("-" * 40)
    logger.info("产率分布:")
    for bucket in sorted(yield_distribution.keys()):
        logger.info(f"  {bucket}-{bucket+10}%: {yield_distribution[bucket]}")
    
    logger.info("=" * 60)
    logger.info(f"Module 1 完成! 成功构建 {len(graph_list)} 个PyG图")
    logger.info("=" * 60)
    
    return graph_list


# ============================================================================
# 测试入口
# ============================================================================

if __name__ == "__main__":
    import sys
    
    json_path = "data/260115_filtered_2"
    
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
    
    graph_list = build_dataset_from_json(json_path)
    
    if graph_list:
        sample = graph_list[0]
        print("\n" + "=" * 50)
        print("样例图数据:")
        print(f"  节点数: {sample.x.size(0)}")
        print(f"  节点特征维度: {sample.x.size(1)}")
        print(f"  核心原子数: {sample.num_core_atoms}")
        print(f"  核心原子索引: {sample.core_indices.tolist()}")
        print(f"  产率: {sample.y.item()*100:.1f}%")
