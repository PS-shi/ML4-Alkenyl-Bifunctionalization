"""
=============================================================================
Module 4: 反应条件预测引擎 (Reaction Condition Predictor) - v3.0
=============================================================================
更新日志 (2026-01-15):
- 全新设计: 输入反应物+产物SMILES，预测最佳反应条件
- 支持预测: 电极组合、溶剂、电解质、试剂、催化剂
- 从5000条候选条件中筛选Top 10
- 完整的日志输出功能

主要功能:
1. 反应输入解析 - 解析反应物和产物SMILES
2. 条件库生成 - 生成所有可能的反应条件组合
3. 批量预测 - 使用GAT模型预测产率
4. Top-K筛选 - 选出最优条件并生成报告
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from itertools import product
import pickle
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

# 支持两种导入方式：作为模块运行 或 直接运行
try:
    from .module1_graph_construction import (
        MolecularGraphBuilder, 
        extract_electrochem_from_data,
        get_molecule_global_features,
        get_combined_molecule_features,
        get_atom_features
    )
    from .module2_dataset import ContextVocab
    from .module3_gat_model import ElectrosynthGAT
except ImportError:
    # 直接运行时使用绝对导入
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.module1_graph_construction import (
        MolecularGraphBuilder, 
        extract_electrochem_from_data,
        get_molecule_global_features,
        get_combined_molecule_features,
        get_atom_features
    )
    from src.module2_dataset import ContextVocab
    from src.module3_gat_model import ElectrosynthGAT


# ============================================================================
# 化学空间表加载
# ============================================================================

def load_chemical_space(space_file: str = 'processed/chemical_space.json') -> Dict[str, Any]:
    """
    从JSON文件加载化学空间表
    
    Returns:
        {
            'solvents': Dict[str, str],  # {name: smiles}
            'electrolytes': Dict[str, str],
            'reagents': Dict[str, str],
            'catalysts': Dict[str, str],
            'anodes': List[str],
            'cathodes': List[str],
            'modes': List[str]
        }
    """
    _logger = logging.getLogger(__name__)
    
    if not os.path.exists(space_file):
        _logger.warning(f"化学空间表不存在: {space_file}，使用默认条件库")
        return None
    
    with open(space_file, 'r', encoding='utf-8') as f:
        space = json.load(f)
    
    _logger.info(f"已加载化学空间表: {space_file}")
    _logger.info(f"  溶剂: {len(space['solvents'])} 种")
    _logger.info(f"  电解质: {len(space['electrolytes'])} 种")
    _logger.info(f"  试剂: {len(space['reagents'])} 种")
    _logger.info(f"  催化剂: {len(space['catalysts'])} 种")
    _logger.info(f"  阳极: {len(space['anodes'])} 种")
    _logger.info(f"  阴极: {len(space['cathodes'])} 种")
    
    return space


# ============================================================================
# 条件库 - 扩展版（默认值，如果未加载化学空间表则使用）
# ============================================================================

# 常用溶剂库
SOLVENT_LIBRARY = {
    'MeCN': 'CC#N',
    'DCM': 'ClCCl',
    'DMF': 'CN(C)C=O',
    'DMSO': 'CS(=O)C',
    'THF': 'C1CCOC1',
    'MeOH': 'CO',
    'EtOH': 'CCO',
    'H2O': 'O',
    'Acetone': 'CC(=O)C',
    'HFIP': 'OC(C(F)(F)F)C(F)(F)F',
    'TFE': 'OCC(F)(F)F',
    'DCE': 'ClCCCl',
    'MeCN/H2O': 'CC#N.O',
    'DMF/H2O': 'CN(C)C=O.O',
    'EtOAc': 'CCOC(=O)C',
    'Toluene': 'Cc1ccccc1',
    'Dioxane': 'C1COCCO1',
}

# 常用电解质库
ELECTROLYTE_LIBRARY = {
    'NaI': '[Na+].[I-]',
    'LiClO4': '[Li+].[O-][Cl](=O)(=O)=O',
    'TBABF4': 'CCCC[N+](CCCC)(CCCC)CCCC.[B-](F)(F)(F)F',
    'TBAClO4': 'CCCC[N+](CCCC)(CCCC)CCCC.[O-][Cl](=O)(=O)=O',
    'TBAPF6': 'CCCC[N+](CCCC)(CCCC)CCCC.[P-](F)(F)(F)(F)(F)F',
    'Et4NBF4': 'CC[N+](CC)(CC)CC.[B-](F)(F)(F)F',
    'KBr': '[K+].[Br-]',
    'NaBr': '[Na+].[Br-]',
    'NaPiv': '[Na+].CC(C)(C)C([O-])=O',
    'LiBr': '[Li+].[Br-]',
    'KI': '[K+].[I-]',
    'NH4Cl': '[NH4+].[Cl-]',
    'Et4NClO4': 'CC[N+](CC)(CC)CC.[O-][Cl](=O)(=O)=O',
    'Bu4NOAc': 'CCCC[N+](CCCC)(CCCC)CCCC.CC([O-])=O',
}

# 常用试剂库
REAGENT_LIBRARY = {
    'None': '',
    'HFIP': 'OC(C(F)(F)F)C(F)(F)F',
    'TFE': 'OCC(F)(F)F',
    'AcOH': 'CC(=O)O',
    'TFA': 'OC(=O)C(F)(F)F',
    'HOAc': 'CC(=O)O',
    'Et3N': 'CCN(CC)CC',
    'DIPEA': 'CC(C)N(C(C)C)CC',
    'Pyridine': 'c1ccncc1',
    'DBU': 'C1CN=C2N1CCCC2',
    'K2CO3': '[K+].[K+].[O-]C([O-])=O',
    'NaOAc': '[Na+].CC([O-])=O',
    'TEMPO': 'CC1(C)CCCC(C)(C)N1[O]',
}

# 常用催化剂库
CATALYST_LIBRARY = {
    'None': '',
    'Pd/C': '',
    'Pd(OAc)2': 'CC(=O)O[Pd]OC(=O)C',
    'NiCl2': '[Ni+2].[Cl-].[Cl-]',
    'FeCl3': '[Fe+3].[Cl-].[Cl-].[Cl-]',
    'CuI': '[Cu+].[I-]',
    'CuBr2': '[Cu+2].[Br-].[Br-]',
    'ZnCl2': '[Zn+2].[Cl-].[Cl-]',
    'MnO2': '[Mn+4].[O-2].[O-2]',
    'Rh2(OAc)4': '',
    'I2': 'II',
    'Ferrocene': '[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1',
}

# 阳极材料
ANODE_MATERIALS = [
    'graphite', 'platinum', 'carbon', 'glassy carbon',
    'reticulated vitreous carbon', 'carbon felt', 'graphite rod',
    'RVC', 'carbon cloth', 'carbon paper'
]

# 阴极材料  
CATHODE_MATERIALS = [
    'graphite', 'platinum', 'carbon', 'stainless steel',
    'nickel', 'platinum wire', 'graphite rod',
    'nickel foam', 'copper', 'stainless-steel'
]

# 电化学模式
ECHEM_MODES = ['CCE', 'CPE']


# ============================================================================
# 电极聚类映射 - 将相似的电极材料归类为标准类别
# ============================================================================

# 阳极聚类映射
ANODE_CLUSTERS = {
    'platinum': [
        'pt', 'platinum', 'pt electrode', 'platinum electrode', 'platinum plate',
        'pt plate', 'platinum plates', 'platinum nanoparticles', 'pt disk',
        'platinum disk', 'pt gauze', 'platinium foil', 'platinum foil', 'pt sheet',
        'platinum grid', 'platinum net', 'pt wire', 'pt(+)', 'pt electrodes',
        'platinum-gauze', 'smooth pt sheets', 'platinium foils', 'platinum spiral'
    ],
    'graphite': [
        'graphite', 'graphite rod', 'graphite plate', 'graphite electrode',
        'graphite (g)', 'graphite felt', 'isostatic graphite', 'isostatic graphite plates',
        'graphite-sk-50', 'graphite sk-50', 'graphite sk- 50', 'ika graphite sk-50',
        'graphite carbon', 'graphite carbon electrode', 'graphite carbon plate',
        'graphite cloth', 'graphite plates', 'graphite-felt', 'graphite felt (+gf)',
        'graphite felt (gf)', 'graphite rods', 'graphite stick', 'graphite sheet',
        'cylindrical graphite', 'electrochemical graphite plate', 'micro-graphite',
        'graphite attached to platinum wire', 'isostatic graphite electrodes',
        'pencil graphite electrode', 'pencil', 'graphite/nickel'
    ],
    'carbon': [
        'carbon', 'c', 'carbon felt', 'carbon fiber', 'carbon fibre', 'carbon cloth',
        'carbon plate', 'carbon rod', 'carbon rods', 'carbon graphite', 'carbon graphite cloth',
        'carbon block', 'carbon electrode', 'carbon anode', 'carbon wire', 'carbon paper',
        'c (felt)', 'c felt', 'c(+)', 'carbon rod electrode', 'carbon cloth anode',
        'pencil/rvc', 'cf'
    ],
    'glassy_carbon': [
        'glassy carbon', 'gc', 'glassy carbon electrode (gc)', 'glassy carbon plate'
    ],
    'rvc': [
        'reticulated vitreous carbon', 'rvc', 'reticulated vitreous carbon electrode',
        'rvc plates', 'reticulated vitreous carbon (rvc)', 'reticulated viterous carbon',
        'reticulated vitreous', 'rvc working electrode'
    ],
    'iron': [
        'fe', 'iron', 'fe rod', 'fe electrode', 'fe plate', 'iron plate',
        'iron plate electrode', 'iron sheet', 'iron rod', 'xc10 fe anode', 'xc10 fe'
    ],
    'zinc': [
        'zn', 'zinc', 'zinc plate', 'zn electrode', 'znic sheet', 'zn metal',
        'zn anode', 'zinc sheet', 'zinc bar', 'zinc foil', 'zinc coated graphite',
        'zinc coated graphite electrode', 'sacrificial zn', 'zn metal connected to steel wire'
    ],
    'magnesium': [
        'mg', 'magnesium', 'mg plate', 'magnesium plate', 'mg foil', 'mg-plate',
        'magnesium rod', 'magnesium sacrificial anode'
    ],
    'aluminum': [
        'aluminum', 'aluminum plate', 'al sacrificial'
    ],
    'stainless_steel': [
        'stainless steel', 'stainless-steel', 'stainless steel sheet',
        'stainless steel rod', 'carbon cloth and stainless steel plate',
        'carbon cloth, stainless steel plate'
    ],
    'special': [
        'boron-doped diamond', 'bdd', 'boron-doped diamond electrode',
        'mercury', 'mercury pool', 'nickel', 'cobalt wire', 'zirconium', 'spiral zr',
        'bivo4 photoanode', 'α-fe2o3', 'c9s8pn on c'
    ]
}

# 阴极聚类映射
CATHODE_CLUSTERS = {
    'platinum': [
        'pt', 'platinum', 'pt electrode', 'platinum electrode', 'platinum plate',
        'pt plate', 'platinum plates', 'platinum wire', 'platinum wire electrode',
        'pt disk', 'platinum disk', 'platinum disc', 'pt gauze', 'platinium foil',
        'platinum foil', 'pt sheet', 'platinum net', 'pt wire', 'pt(-)', 'pt cathode',
        'pt electrodes', 'platinum sheet', 'platinum sheet electrode', 'pt plate electrode',
        'pt wire counter electrode', 'platinium foils', 'smooth pt sheets',
        'platinum spiral', 'platinum cylindrical', 'platinum coated titanium',
        'platinum coated niobium', 'platinum-plated copper'
    ],
    'graphite': [
        'graphite', 'graphite rod', 'graphite plate', 'graphite plate (gp)',
        'graphite electrode', 'graphite felt', 'graphite felt (-gf)',
        'isostatic graphite', 'isostatic graphite plates', 'isostatic graphite electrodes',
        'graphite carbon', 'graphite carbon plate', 'graphite rods', 'graphite-plate',
        'micro-graphite', 'graphite attached to copper wire', 'graphite powder',
        'selenographite'
    ],
    'carbon': [
        'carbon', 'c', 'carbon felt', 'carbon fiber', 'carbon cloth', 'carbon plate',
        'carbon rod', 'carbon rods', 'carbon graphite', 'carbon electrode',
        'carbon cathode', 'carbon paper', 'carbon felt cathode', 'carbon cloth electrode',
        'cf', 'carbon nanotube support', 'reduced carbon black oxide',
        'nitrogen doped carbon incarcerated zinc hydrochloric acid',
        'solid-supported catalyst on carbon nanotube support'
    ],
    'glassy_carbon': [
        'gc'
    ],
    'rvc': [
        'reticulated vitreous carbon', 'rvc', 'reticulated vitreous carbon (rvc)',
        '100 ppi rvc', 'reticulated vitreous carbon (rvc) cathode',
        'rvc connected to steel wire'
    ],
    'nickel': [
        'ni', 'nickel', 'ni foam', 'nickel foam', 'nickel plate', 'ni plate',
        'nickel foam electrode', 'ni foam electrode', 'nickel sheet', 'ni grid',
        'nickel-plated', 'ika nickel', 'nickel cathode', 'nickel plate electrodes',
        'nickel form', 'nickel rod', 'nickel foam cathode', 'foamed nickel',
        'foamed nickel electrode', 'activated ni cathode', 'ni film'
    ],
    'stainless_steel': [
        'steel', 'stainless steel', 'stainless-steel', 'stainless steel (ss)',
        'stainless steel electrode', 'stainless steel wire', 'stainless steel plate',
        'stainless-steel plate', 'stainless steel cathode', 'stainless steel rod',
        'stainless steel wire/ni foam'
    ],
    'copper': [
        'cu', 'copper', 'cu foil', 'cu sheet', 'cu plate', 'copper foam electrode (cf)',
        'copper spiral'
    ],
    'iron': [
        'fe', 'iron', 'iron plate', 'iron sheet', 'fe plate', 'iron rod', 'fe-cu catalyst'
    ],
    'zinc': [
        'zinc', 'zinc plate', 'zinc sheet', 'zinc foil'
    ],
    'special': [
        'mercury', 'magnesium', 'aluminium plate', 'aluminum sheet',
        'tin', 'sn', 'tin foil', 'lead sheet', 'pb sheet', 'sm', 'pd sheet', 'ag'
    ]
}


def cluster_electrodes(electrode_list: List[str], cluster_map: Dict[str, List[str]]) -> Dict[str, str]:
    """
    将电极列表聚类为标准类别
    
    Args:
        electrode_list: 原始电极列表
        cluster_map: 聚类映射字典
        
    Returns:
        {标准类别名: 代表性电极名}
    """
    clustered = {}
    
    for cluster_name, variants in cluster_map.items():
        # 找到列表中属于这个聚类的第一个电极作为代表
        for electrode in electrode_list:
            electrode_lower = electrode.lower().strip()
            if electrode_lower in [v.lower() for v in variants]:
                if cluster_name not in clustered:
                    clustered[cluster_name] = electrode
                break
    
    return clustered


def get_clustered_electrodes() -> Tuple[List[str], List[str]]:
    """
    获取聚类后的标准电极列表
    
    Returns:
        (anodes_list, cathodes_list)
    """
    # 标准阳极（按常用程度排序）
    standard_anodes = [
        'graphite',           # 最常用
        'platinum',           # 贵金属
        'carbon',             # 通用碳材料
        'glassy carbon',      # 玻璃碳
        'reticulated vitreous carbon',  # RVC
        'iron',               # 牺牲阳极
        'zinc',               # 牺牲阳极
        'magnesium',          # 牺牲阳极
        'stainless steel',    # 不锈钢
        'nickel'              # 镍
    ]
    
    # 标准阴极（按常用程度排序）
    standard_cathodes = [
        'platinum',           # 最常用
        'stainless steel',    # 不锈钢
        'nickel foam',        # 镍泡沫
        'graphite',           # 石墨
        'carbon',             # 碳
        'nickel',             # 镍板
        'copper',             # 铜
        'iron',               # 铁
        'reticulated vitreous carbon',  # RVC
        'glassy carbon'       # 玻璃碳
    ]
    
    return standard_anodes, standard_cathodes


# ============================================================================
# 数据类定义
# ============================================================================

@dataclass
class ReactionInput:
    """反应输入数据类"""
    reactant_smiles: List[str]  # 反应物SMILES列表
    product_smiles: str         # 产物SMILES
    reaction_smiles: str = ""   # 完整反应式 (可选)
    
    def __post_init__(self):
        if not self.reaction_smiles and self.reactant_smiles:
            reactants = ".".join(self.reactant_smiles)
            self.reaction_smiles = f"{reactants}>>{self.product_smiles}"


@dataclass
class ReactionCondition:
    """反应条件数据类"""
    # 电极
    anode: str
    cathode: str
    
    # 溶剂
    solvent_name: str
    solvent_smiles: str
    
    # 电解质
    electrolyte_name: str
    electrolyte_smiles: str
    
    # 试剂
    reagent_name: str
    reagent_smiles: str
    
    # 催化剂
    catalyst_name: str
    catalyst_smiles: str
    
    # 电化学模式
    mode: str = 'CCE'
    
    # 电化学参数
    current_density: float = 10.0
    
    def __repr__(self):
        return (f"Condition(anode={self.anode}, cathode={self.cathode}, "
                f"solvent={self.solvent_name}, electrolyte={self.electrolyte_name}, "
                f"reagent={self.reagent_name}, catalyst={self.catalyst_name}, mode={self.mode})")
    
    def to_dict(self) -> Dict:
        return {
            'anode': self.anode,
            'cathode': self.cathode,
            'solvent_name': self.solvent_name,
            'solvent_smiles': self.solvent_smiles,
            'electrolyte_name': self.electrolyte_name,
            'electrolyte_smiles': self.electrolyte_smiles,
            'reagent_name': self.reagent_name,
            'reagent_smiles': self.reagent_smiles,
            'catalyst_name': self.catalyst_name,
            'catalyst_smiles': self.catalyst_smiles,
            'mode': self.mode,
            'current_density': self.current_density
        }


@dataclass
class PredictionResult:
    """预测结果数据类"""
    condition: ReactionCondition
    predicted_yield: float
    rank: int = 0
    
    def to_dict(self) -> Dict:
        result = self.condition.to_dict()
        result['predicted_yield'] = self.predicted_yield
        result['rank'] = self.rank
        return result


# ============================================================================
# 条件生成器
# ============================================================================

class ConditionGenerator:
    """反应条件组合生成器"""
    
    def __init__(
        self,
        solvents: Dict[str, str] = None,
        electrolytes: Dict[str, str] = None,
        reagents: Dict[str, str] = None,
        catalysts: Dict[str, str] = None,
        anodes: List[str] = None,
        cathodes: List[str] = None,
        modes: List[str] = None,
        chemical_space_file: str = 'processed/chemical_space.json',
        max_solvents: int = 20,       # 限制溶剂数量
        max_electrolytes: int = 15,   # 限制电解质数量
        max_reagents: int = None,     # 试剂不限制（保留全部）
        max_catalysts: int = None,    # 催化剂不限制（保留全部）
        max_anodes: int = 10,         # 阳极减少
        max_cathodes: int = 10,       # 阴极减少
        use_clustered_electrodes: bool = True  # 使用聚类后的标准电极
    ):
        # 优先从化学空间表加载
        if os.path.exists(chemical_space_file):
            space = load_chemical_space(chemical_space_file)
            if space:
                self.solvents = solvents or space['solvents']
                self.electrolytes = electrolytes or space['electrolytes']
                self.reagents = reagents or space['reagents']
                self.catalysts = catalysts or space['catalysts']
                self.anodes = anodes or space['anodes']
                self.cathodes = cathodes or space['cathodes']
                self.modes = modes or space['modes']
            else:
                # 如果加载失败，使用默认值
                self.solvents = solvents or SOLVENT_LIBRARY
                self.electrolytes = electrolytes or ELECTROLYTE_LIBRARY
                self.reagents = reagents or REAGENT_LIBRARY
                self.catalysts = catalysts or CATALYST_LIBRARY
                self.anodes = anodes or ANODE_MATERIALS[:6]
                self.cathodes = cathodes or CATHODE_MATERIALS[:6]
                self.modes = modes or ECHEM_MODES
        else:
            # 如果文件不存在，使用默认值
            self.solvents = solvents or SOLVENT_LIBRARY
            self.electrolytes = electrolytes or ELECTROLYTE_LIBRARY
            self.reagents = reagents or REAGENT_LIBRARY
            self.catalysts = catalysts or CATALYST_LIBRARY
            self.anodes = anodes or ANODE_MATERIALS[:6]
            self.cathodes = cathodes or CATHODE_MATERIALS[:6]
            self.modes = modes or ECHEM_MODES
        
        # 使用聚类后的标准电极（大幅减少组合数）
        if use_clustered_electrodes:
            standard_anodes, standard_cathodes = get_clustered_electrodes()
            self.anodes = anodes or standard_anodes
            self.cathodes = cathodes or standard_cathodes
            logging.info(f"使用聚类后的标准电极: {len(self.anodes)}个阳极, {len(self.cathodes)}个阴极")
        
        # 精简化学空间 - 只保留最常用的前N个（按出现频率排序）
        # 注意：催化剂和试剂默认不精简（max值为None时保留全部）
        if isinstance(self.solvents, dict) and max_solvents is not None:
            self.solvents = dict(list(self.solvents.items())[:max_solvents])
        if isinstance(self.electrolytes, dict) and max_electrolytes is not None:
            self.electrolytes = dict(list(self.electrolytes.items())[:max_electrolytes])
        if isinstance(self.reagents, dict) and max_reagents is not None:
            self.reagents = dict(list(self.reagents.items())[:max_reagents])
        if isinstance(self.catalysts, dict) and max_catalysts is not None:
            self.catalysts = dict(list(self.catalysts.items())[:max_catalysts])
        if isinstance(self.anodes, list) and not use_clustered_electrodes and max_anodes is not None:
            self.anodes = self.anodes[:max_anodes]
        if isinstance(self.cathodes, list) and not use_clustered_electrodes and max_cathodes is not None:
            self.cathodes = self.cathodes[:max_cathodes]
        
        # 打印化学空间统计
        logging.info(f"化学空间配置:")
        logging.info(f"  溶剂: {len(self.solvents)}种 {'(已精简)' if max_solvents else '(完整)'}")
        logging.info(f"  电解质: {len(self.electrolytes)}种 {'(已精简)' if max_electrolytes else '(完整)'}")
        logging.info(f"  试剂: {len(self.reagents)}种 (完整保留)")
        logging.info(f"  催化剂: {len(self.catalysts)}种 (完整保留)")
        logging.info(f"  阳极: {len(self.anodes)}种")
        logging.info(f"  阴极: {len(self.cathodes)}种")
    
    def get_total_combinations(self) -> int:
        """计算所有可能的组合数"""
        return (len(self.solvents) * len(self.electrolytes) * 
                len(self.reagents) * len(self.catalysts) *
                len(self.anodes) * len(self.cathodes) * len(self.modes))
    
    def generate_combinations(
        self, 
        max_combinations: int = 5000,
        strategy: str = 'random'
    ) -> List[ReactionCondition]:
        """
        生成条件组合
        
        Args:
            max_combinations: 最大组合数
            strategy: 生成策略 ('random', 'full', 'balanced')
        """
        conditions = []
        
        if strategy == 'full':
            # 生成所有组合（按顺序）
            for solv_name, solv_smiles in self.solvents.items():
                for elec_name, elec_smiles in self.electrolytes.items():
                    for reag_name, reag_smiles in self.reagents.items():
                        for cat_name, cat_smiles in self.catalysts.items():
                            for anode in self.anodes:
                                for cathode in self.cathodes:
                                    for mode in self.modes:
                                        condition = ReactionCondition(
                                            anode=anode,
                                            cathode=cathode,
                                            solvent_name=solv_name,
                                            solvent_smiles=solv_smiles,
                                            electrolyte_name=elec_name,
                                            electrolyte_smiles=elec_smiles,
                                            reagent_name=reag_name,
                                            reagent_smiles=reag_smiles,
                                            catalyst_name=cat_name,
                                            catalyst_smiles=cat_smiles,
                                            mode=mode
                                        )
                                        conditions.append(condition)
                                        
                                        if len(conditions) >= max_combinations:
                                            return conditions
        
        elif strategy == 'random':
            # 随机采样 - 直接随机选择，不枚举所有组合（避免内存溢出）
            import random
            random.seed(42)
            
            solvent_list = list(self.solvents.items())
            electrolyte_list = list(self.electrolytes.items())
            reagent_list = list(self.reagents.items())
            catalyst_list = list(self.catalysts.items())
            
            seen = set()
            attempts = 0
            max_attempts = max_combinations * 3  # 防止死循环
            
            while len(conditions) < max_combinations and attempts < max_attempts:
                attempts += 1
                
                solv_name, solv_smiles = random.choice(solvent_list)
                elec_name, elec_smiles = random.choice(electrolyte_list)
                reag_name, reag_smiles = random.choice(reagent_list)
                cat_name, cat_smiles = random.choice(catalyst_list)
                anode = random.choice(self.anodes)
                cathode = random.choice(self.cathodes)
                mode = random.choice(self.modes)
                
                # 检查是否重复
                key = (solv_name, elec_name, reag_name, cat_name, anode, cathode, mode)
                if key in seen:
                    continue
                seen.add(key)
                
                condition = ReactionCondition(
                    anode=anode,
                    cathode=cathode,
                    solvent_name=solv_name,
                    solvent_smiles=solv_smiles,
                    electrolyte_name=elec_name,
                    electrolyte_smiles=elec_smiles,
                    reagent_name=reag_name,
                    reagent_smiles=reag_smiles,
                    catalyst_name=cat_name,
                    catalyst_smiles=cat_smiles,
                    mode=mode
                )
                conditions.append(condition)
        
        elif strategy == 'balanced':
            # 平衡采样 - 确保每种成分都有代表，不枚举所有组合
            import random
            random.seed(42)
            
            solvent_list = list(self.solvents.items())
            electrolyte_list = list(self.electrolytes.items())
            reagent_list = list(self.reagents.items())
            catalyst_list = list(self.catalysts.items())
            
            # 首先确保每种关键成分至少出现一次
            seen_solvents = set()
            seen_electrolytes = set()
            seen_anodes = set()
            seen_cathodes = set()
            seen_combos = set()
            
            attempts = 0
            max_attempts = max_combinations * 5
            
            while len(conditions) < max_combinations and attempts < max_attempts:
                attempts += 1
                
                # 优先选择还未出现的成分
                if len(seen_solvents) < len(solvent_list):
                    remaining = [(n, s) for n, s in solvent_list if n not in seen_solvents]
                    solv_name, solv_smiles = random.choice(remaining) if remaining else random.choice(solvent_list)
                else:
                    solv_name, solv_smiles = random.choice(solvent_list)
                
                if len(seen_electrolytes) < len(electrolyte_list):
                    remaining = [(n, s) for n, s in electrolyte_list if n not in seen_electrolytes]
                    elec_name, elec_smiles = random.choice(remaining) if remaining else random.choice(electrolyte_list)
                else:
                    elec_name, elec_smiles = random.choice(electrolyte_list)
                
                if len(seen_anodes) < len(self.anodes):
                    remaining = [a for a in self.anodes if a not in seen_anodes]
                    anode = random.choice(remaining) if remaining else random.choice(self.anodes)
                else:
                    anode = random.choice(self.anodes)
                
                if len(seen_cathodes) < len(self.cathodes):
                    remaining = [c for c in self.cathodes if c not in seen_cathodes]
                    cathode = random.choice(remaining) if remaining else random.choice(self.cathodes)
                else:
                    cathode = random.choice(self.cathodes)
                
                reag_name, reag_smiles = random.choice(reagent_list)
                cat_name, cat_smiles = random.choice(catalyst_list)
                mode = random.choice(self.modes)
                
                # 检查是否重复
                key = (solv_name, elec_name, reag_name, cat_name, anode, cathode, mode)
                if key in seen_combos:
                    continue
                seen_combos.add(key)
                
                condition = ReactionCondition(
                    anode=anode,
                    cathode=cathode,
                    solvent_name=solv_name,
                    solvent_smiles=solv_smiles,
                    electrolyte_name=elec_name,
                    electrolyte_smiles=elec_smiles,
                    reagent_name=reag_name,
                    reagent_smiles=reag_smiles,
                    catalyst_name=cat_name,
                    catalyst_smiles=cat_smiles,
                    mode=mode
                )
                conditions.append(condition)
                
                seen_solvents.add(solv_name)
                seen_electrolytes.add(elec_name)
                seen_anodes.add(anode)
                seen_cathodes.add(cathode)
        
        return conditions


# ============================================================================
# 反应条件预测引擎
# ============================================================================

class ReactionConditionPredictor:
    """反应条件预测引擎 v3.0"""
    
    def __init__(
        self,
        model_path: str,
        vocab_path: str,
        device: torch.device = None,
        logger: logging.Logger = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logger or logging.getLogger(__name__)
        
        # 加载词典
        self.vocab = ContextVocab.load(vocab_path)
        self.logger.info(f"词典已加载: {vocab_path}")
        
        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        vocab_sizes = checkpoint.get('vocab_sizes', self.vocab.get_vocab_sizes())
        
        self.model = ElectrosynthGAT(
            node_in_dim=42,
            edge_dim=7,
            hidden_dim=128,
            num_gat_layers=3,
            num_heads=4,
            mol_feature_dim=32,
            vocab_sizes=vocab_sizes,
            dropout=0.2
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        self.logger.info(f"模型已加载: {model_path}")
        
        self.graph_builder = MolecularGraphBuilder()
    
    def parse_reaction(self, reaction_input: ReactionInput) -> Optional[Tuple[Data, List[int]]]:
        """
        解析反应输入，构建产物图
        
        Returns:
            (base_graph, core_indices) or None
        """
        product_smiles = reaction_input.product_smiles
        
        # 构建产物分子图
        graph_result = self.graph_builder.smiles_to_graph(product_smiles)
        if graph_result is None:
            self.logger.error(f"无法解析产物SMILES: {product_smiles}")
            return None
        
        node_features, edge_index, edge_attr, mol = graph_result
        num_nodes = node_features.size(0)
        
        # 自动识别核心原子（烯烃双官能化的反应中心）
        core_indices = self._identify_core_atoms(
            reaction_input.reactant_smiles,
            product_smiles,
            mol
        )
        
        if core_indices is None or len(core_indices) < 3:
            # 如果无法识别，使用启发式方法
            self.logger.warning("使用启发式方法识别核心原子")
            core_indices = self._heuristic_core_atoms(mol)
        
        # 验证核心索引
        valid_cores = [idx for idx in core_indices if 0 <= idx < num_nodes]
        if len(valid_cores) < 3:
            self.logger.error(f"有效核心原子数不足: {len(valid_cores)}")
            return None
        
        # 填充到4个
        core_indices_padded = valid_cores[:4] + [-1] * (4 - len(valid_cores[:4]))
        core_indices_tensor = torch.tensor(core_indices_padded, dtype=torch.long)
        
        core_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for idx in valid_cores[:4]:
            if idx >= 0:
                core_mask[idx] = True
        
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            core_indices=core_indices_tensor,
            core_mask=core_mask,
            num_core_atoms=len(valid_cores[:4])
        )
        
        return data, valid_cores
    
    def _identify_core_atoms(
        self,
        reactant_smiles: List[str],
        product_smiles: str,
        product_mol: Chem.Mol
    ) -> Optional[List[int]]:
        """
        通过比较反应物和产物识别核心原子
        """
        try:
            # 解析产物
            product_mol = Chem.MolFromSmiles(product_smiles)
            if product_mol is None:
                return None
            
            # 寻找sp3碳原子（可能是原来的双键碳）
            potential_cores = []
            for atom in product_mol.GetAtoms():
                if atom.GetSymbol() == 'C':
                    # SP3碳可能是反应中心
                    if atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3:
                        # 检查是否连接杂原子或特殊基团
                        hetero_neighbors = 0
                        for neighbor in atom.GetNeighbors():
                            if neighbor.GetSymbol() not in ['C', 'H']:
                                hetero_neighbors += 1
                        if hetero_neighbors > 0:
                            potential_cores.append((atom.GetIdx(), hetero_neighbors))
            
            # 按杂原子数排序，取前4个
            potential_cores.sort(key=lambda x: x[1], reverse=True)
            core_indices = [idx for idx, _ in potential_cores[:4]]
            
            if len(core_indices) >= 3:
                return core_indices
            
        except Exception as e:
            self.logger.debug(f"核心原子识别失败: {e}")
        
        return None
    
    def _heuristic_core_atoms(self, mol: Chem.Mol) -> List[int]:
        """
        启发式方法识别核心原子
        """
        # 策略1: 找所有连接杂原子的碳
        cores = []
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'C':
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() not in ['C', 'H']:
                        cores.append(atom.GetIdx())
                        break
        
        # 如果不够，添加环上的碳
        if len(cores) < 3:
            for atom in mol.GetAtoms():
                if atom.GetSymbol() == 'C' and atom.IsInRing():
                    if atom.GetIdx() not in cores:
                        cores.append(atom.GetIdx())
        
        # 如果还不够，添加任意碳
        if len(cores) < 3:
            for atom in mol.GetAtoms():
                if atom.GetSymbol() == 'C':
                    if atom.GetIdx() not in cores:
                        cores.append(atom.GetIdx())
        
        return cores[:4]
    
    def encode_condition(self, data: Data, condition: ReactionCondition) -> Data:
        """将反应条件编码到图数据中"""
        # 试剂特征
        data.reagent_features = torch.tensor(
            get_molecule_global_features(condition.reagent_smiles, 32)
            if condition.reagent_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 溶剂特征
        data.solvent_features = torch.tensor(
            get_molecule_global_features(condition.solvent_smiles, 32)
            if condition.solvent_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 催化剂特征
        data.catalyst_features = torch.tensor(
            get_molecule_global_features(condition.catalyst_smiles, 32)
            if condition.catalyst_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 电解质特征
        data.electrolyte_features = torch.tensor(
            get_molecule_global_features(condition.electrolyte_smiles, 32)
            if condition.electrolyte_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 电极编码
        data.electrode_indices = self.vocab.encode_electrode(
            condition.anode, condition.cathode
        )
        
        # 模式编码
        data.mode_index = self.vocab.encode_mode(condition.mode)
        
        # 电化学参数向量
        data.echem_vector = torch.tensor([
            0.0,  # current
            condition.current_density / 100.0,  # current_density
            0.0,  # potential
            0.0   # charge
        ], dtype=torch.float)
        
        # 占位符（预测时不需要真实值）
        data.y = torch.tensor([0.0], dtype=torch.float)
        
        return data
    
    @torch.no_grad()
    def predict_batch(
        self,
        base_data: Data,
        conditions: List[ReactionCondition],
        batch_size: int = 64
    ) -> List[Tuple[ReactionCondition, float]]:
        """批量预测"""
        results = []
        
        for i in tqdm(range(0, len(conditions), batch_size), desc="预测反应条件"):
            batch_conditions = conditions[i:i + batch_size]
            
            batch_data = []
            for cond in batch_conditions:
                # 克隆基础图数据
                data = Data(
                    x=base_data.x.clone(),
                    edge_index=base_data.edge_index.clone(),
                    edge_attr=base_data.edge_attr.clone(),
                    core_indices=base_data.core_indices.clone(),
                    core_mask=base_data.core_mask.clone(),
                    num_core_atoms=base_data.num_core_atoms
                )
                # 编码条件
                data = self.encode_condition(data, cond)
                batch_data.append(data)
            
            # 批量处理
            batch = Batch.from_data_list(batch_data)
            batch = batch.to(self.device)
            
            # 模型预测
            preds = self.model(batch)
            preds = preds.cpu().numpy().flatten() * 100  # 转换为百分比
            
            for cond, pred in zip(batch_conditions, preds):
                # 限制在0-100范围内
                pred = float(max(0, min(100, pred)))
                results.append((cond, pred))
        
        return results
    
    def predict_conditions(
        self,
        reaction_input: ReactionInput,
        num_conditions: int = 5000,
        top_k: int = 10,
        diversity_filter: bool = True,
        batch_size: int = 64
    ) -> List[PredictionResult]:
        """
        预测最佳反应条件
        
        Args:
            reaction_input: 反应输入（反应物+产物）
            num_conditions: 候选条件数量
            top_k: 返回Top K条件
            diversity_filter: 是否启用多样性过滤
            batch_size: 批处理大小
            
        Returns:
            Top K预测结果列表
        """
        # 解析反应
        parse_result = self.parse_reaction(reaction_input)
        if parse_result is None:
            self.logger.error("反应解析失败")
            return []
        
        base_data, core_indices = parse_result
        self.logger.info(f"产物图节点数: {base_data.x.size(0)}")
        self.logger.info(f"核心原子索引: {core_indices}")
        
        # 生成候选条件
        generator = ConditionGenerator()
        self.logger.info(f"理论组合数: {generator.get_total_combinations()}")
        
        conditions = generator.generate_combinations(
            max_combinations=num_conditions,
            strategy='balanced'
        )
        self.logger.info(f"实际生成条件数: {len(conditions)}")
        
        # 批量预测
        all_results = self.predict_batch(base_data, conditions, batch_size)
        
        # 排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        
        # 筛选Top K
        if diversity_filter:
            selected = self._diversity_selection(all_results, top_k)
        else:
            selected = all_results[:top_k]
        
        # 封装结果
        final_results = []
        for rank, (cond, pred_yield) in enumerate(selected, 1):
            result = PredictionResult(
                condition=cond,
                predicted_yield=pred_yield,
                rank=rank
            )
            final_results.append(result)
        
        return final_results
    
    def predict_conditions_batched(
        self,
        reaction_input: ReactionInput,
        total_conditions: int = 10000000,  # 总条件数：1000万
        batch_size_conditions: int = 1000000,  # 每批100万条件
        inference_batch_size: int = 128,  # 模型推理批大小
        top_k: int = 10,
        diversity_filter: bool = True
    ) -> List[PredictionResult]:
        """
        分批预测最佳反应条件（避免内存溢出）
        
        策略：
        1. 将总条件分成多个批次（每批100万）
        2. 每批随机生成条件，预测后只保留该批最好的1条
        3. 最后从所有批次的冠军中选出Top K
        
        Args:
            reaction_input: 反应输入
            total_conditions: 总条件数（默认1000万）
            batch_size_conditions: 每批条件数（默认100万）
            inference_batch_size: 模型推理的batch大小
            top_k: 最终返回Top K
            diversity_filter: 是否多样性筛选
            
        Returns:
            Top K预测结果
        """
        import gc
        
        # 解析反应
        parse_result = self.parse_reaction(reaction_input)
        if parse_result is None:
            self.logger.error("反应解析失败")
            return []
        
        base_data, core_indices = parse_result
        self.logger.info(f"产物图节点数: {base_data.x.size(0)}")
        self.logger.info(f"核心原子索引: {core_indices}")
        
        # 创建条件生成器
        generator = ConditionGenerator()
        total_theoretical = generator.get_total_combinations()
        self.logger.info(f"理论组合数: {total_theoretical:,}")
        
        # 计算批次数
        num_batches = (total_conditions + batch_size_conditions - 1) // batch_size_conditions
        self.logger.info(f"分批预测: {num_batches}个批次, 每批{batch_size_conditions:,}条")
        self.logger.info(f"总预测条件数: {total_conditions:,}")
        
        # 存储每批的最佳结果
        batch_winners = []
        
        # 分批处理
        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size_conditions
            current_batch_size = min(batch_size_conditions, total_conditions - batch_start)
            
            self.logger.info(f"\n━━━ 批次 {batch_idx + 1}/{num_batches} ━━━")
            self.logger.info(f"生成 {current_batch_size:,} 个随机条件...")
            
            # 生成当前批次的条件（使用不同的随机种子）
            import random
            random.seed(42 + batch_idx * 1000)  # 每批使用不同种子
            
            # 直接随机生成条件（不枚举所有组合）
            conditions = self._generate_random_conditions(generator, current_batch_size, seed=42 + batch_idx * 1000)
            
            self.logger.info(f"开始预测...")
            
            # 批量预测
            batch_results = self.predict_batch(base_data, conditions, inference_batch_size)
            
            # 找出当前批次最好的
            if batch_results:
                best_cond, best_yield = max(batch_results, key=lambda x: x[1])
                batch_winners.append((best_cond, best_yield))
                self.logger.info(f"批次 {batch_idx + 1} 最佳: 产率 {best_yield:.1f}%, "
                               f"电极: {best_cond.anode}/{best_cond.cathode}")
            
            # 清理内存
            del conditions
            del batch_results
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        self.logger.info(f"\n━━━ 汇总所有批次冠军 ━━━")
        self.logger.info(f"共 {len(batch_winners)} 个批次冠军")
        
        # 排序所有批次冠军
        batch_winners.sort(key=lambda x: x[1], reverse=True)
        
        # 筛选Top K
        if diversity_filter:
            selected = self._diversity_selection(batch_winners, top_k)
        else:
            selected = batch_winners[:top_k]
        
        # 封装结果
        final_results = []
        for rank, (cond, pred_yield) in enumerate(selected, 1):
            result = PredictionResult(
                condition=cond,
                predicted_yield=pred_yield,
                rank=rank
            )
            final_results.append(result)
        
        return final_results
    
    def _generate_random_conditions(
        self,
        generator: 'ConditionGenerator',
        num_conditions: int,
        seed: int = 42
    ) -> List[ReactionCondition]:
        """
        高效随机生成条件（不枚举所有组合）
        """
        import random
        random.seed(seed)
        
        conditions = []
        seen = set()
        
        solvent_list = list(generator.solvents.items())
        electrolyte_list = list(generator.electrolytes.items())
        reagent_list = list(generator.reagents.items())
        catalyst_list = list(generator.catalysts.items())
        
        max_attempts = num_conditions * 3
        attempts = 0
        
        while len(conditions) < num_conditions and attempts < max_attempts:
            attempts += 1
            
            solv_name, solv_smiles = random.choice(solvent_list)
            elec_name, elec_smiles = random.choice(electrolyte_list)
            reag_name, reag_smiles = random.choice(reagent_list)
            cat_name, cat_smiles = random.choice(catalyst_list)
            anode = random.choice(generator.anodes)
            cathode = random.choice(generator.cathodes)
            mode = random.choice(generator.modes)
            
            key = (solv_name, elec_name, reag_name, cat_name, anode, cathode, mode)
            if key in seen:
                continue
            seen.add(key)
            
            condition = ReactionCondition(
                anode=anode,
                cathode=cathode,
                solvent_name=solv_name,
                solvent_smiles=solv_smiles,
                electrolyte_name=elec_name,
                electrolyte_smiles=elec_smiles,
                reagent_name=reag_name,
                reagent_smiles=reag_smiles,
                catalyst_name=cat_name,
                catalyst_smiles=cat_smiles,
                mode=mode
            )
            conditions.append(condition)
        
        return conditions

    def _diversity_selection(
        self,
        results: List[Tuple[ReactionCondition, float]],
        top_k: int
    ) -> List[Tuple[ReactionCondition, float]]:
        """
        多样性筛选，确保结果包含不同类型的条件组合
        """
        selected = []
        seen_solvents = set()
        seen_electrolytes = set()
        seen_electrodes = set()
        seen_reagents = set()
        
        for cond, pred in results:
            if len(selected) >= top_k:
                break
            
            solvent_key = cond.solvent_name
            electrolyte_key = cond.electrolyte_name
            electrode_key = f"{cond.anode}-{cond.cathode}"
            reagent_key = cond.reagent_name
            
            # 计算多样性分数
            diversity_score = (
                (solvent_key not in seen_solvents) +
                (electrolyte_key not in seen_electrolytes) +
                (electrode_key not in seen_electrodes) +
                (reagent_key not in seen_reagents)
            )
            
            # 前半部分优先多样性，后半部分优先产率
            if len(selected) < top_k // 2:
                if diversity_score >= 1 or len(selected) == 0:
                    selected.append((cond, pred))
                    seen_solvents.add(solvent_key)
                    seen_electrolytes.add(electrolyte_key)
                    seen_electrodes.add(electrode_key)
                    seen_reagents.add(reagent_key)
            else:
                selected.append((cond, pred))
                seen_solvents.add(solvent_key)
                seen_electrolytes.add(electrolyte_key)
                seen_electrodes.add(electrode_key)
                seen_reagents.add(reagent_key)
        
        # 补充不足的部分
        if len(selected) < top_k:
            for cond, pred in results:
                if (cond, pred) not in selected:
                    selected.append((cond, pred))
                    if len(selected) >= top_k:
                        break
        
        return selected


# ============================================================================
# 日志和报告生成
# ============================================================================

class PredictionLogger:
    """预测日志记录器"""
    
    def __init__(self, log_dir: str = 'logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"module4_prediction_{self.timestamp}.log"
        
        # 配置logger
        self.logger = logging.getLogger(f'ReactionPredictor_{self.timestamp}')
        self.logger.setLevel(logging.INFO)
        
        # 清除之前的handlers
        self.logger.handlers = []
        
        # 文件handler
        file_handler = logging.FileHandler(self.log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        self.logger.addHandler(file_handler)
        
        # 控制台handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(
            logging.Formatter('%(levelname)s - %(message)s')
        )
        self.logger.addHandler(console_handler)
    
    def log_header(self, reaction_input: ReactionInput):
        """记录日志头部"""
        self.logger.info("=" * 80)
        self.logger.info("Module 4: 反应条件预测引擎 (v3.0)")
        self.logger.info("=" * 80)
        self.logger.info(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("")
        self.logger.info("【反应输入】")
        self.logger.info(f"反应物 (Reactants):")
        for i, smiles in enumerate(reaction_input.reactant_smiles, 1):
            self.logger.info(f"  {i}. {smiles}")
        self.logger.info(f"产物 (Product): {reaction_input.product_smiles}")
        self.logger.info(f"反应式: {reaction_input.reaction_smiles}")
        self.logger.info("")
    
    def log_results(
        self,
        results: List[PredictionResult],
        num_candidates: int
    ):
        """记录预测结果"""
        self.logger.info("=" * 80)
        self.logger.info(f"【预测结果】从 {num_candidates} 条候选条件中筛选 Top {len(results)}")
        self.logger.info("=" * 80)
        
        for result in results:
            cond = result.condition
            self.logger.info("")
            self.logger.info(f"━━━━━━ 排名 #{result.rank} ━━━━━━")
            self.logger.info(f"预测产率: {result.predicted_yield:.1f}%")
            self.logger.info(f"")
            self.logger.info(f"【电极组合】")
            self.logger.info(f"  阳极 (Anode):   {cond.anode}")
            self.logger.info(f"  阴极 (Cathode): {cond.cathode}")
            self.logger.info(f"")
            self.logger.info(f"【溶剂 (Solvent)】")
            self.logger.info(f"  名称:  {cond.solvent_name}")
            self.logger.info(f"  SMILES: {cond.solvent_smiles}")
            self.logger.info(f"")
            self.logger.info(f"【电解质 (Electrolyte)】")
            self.logger.info(f"  名称:  {cond.electrolyte_name}")
            self.logger.info(f"  SMILES: {cond.electrolyte_smiles}")
            self.logger.info(f"")
            self.logger.info(f"【试剂 (Reagent)】")
            self.logger.info(f"  名称:  {cond.reagent_name}")
            self.logger.info(f"  SMILES: {cond.reagent_smiles if cond.reagent_smiles else 'N/A'}")
            self.logger.info(f"")
            self.logger.info(f"【催化剂 (Catalyst)】")
            self.logger.info(f"  名称:  {cond.catalyst_name}")
            self.logger.info(f"  SMILES: {cond.catalyst_smiles if cond.catalyst_smiles else 'N/A'}")
            self.logger.info(f"")
            self.logger.info(f"【电化学模式】")
            self.logger.info(f"  模式: {cond.mode}")
        
        self.logger.info("")
        self.logger.info("=" * 80)
    
    def log_summary_table(self, results: List[PredictionResult]):
        """记录汇总表格"""
        self.logger.info("")
        self.logger.info("【汇总表格】")
        self.logger.info("=" * 120)
        header = f"{'Rank':<6}{'Yield':<10}{'Solvent':<15}{'Electrolyte':<15}{'Reagent':<12}{'Catalyst':<12}{'Anode':<15}{'Cathode':<15}{'Mode':<6}"
        self.logger.info(header)
        self.logger.info("-" * 120)
        
        for result in results:
            cond = result.condition
            row = (
                f"{result.rank:<6}"
                f"{result.predicted_yield:.1f}%{'':<5}"
                f"{cond.solvent_name[:13]:<15}"
                f"{cond.electrolyte_name[:13]:<15}"
                f"{cond.reagent_name[:10]:<12}"
                f"{cond.catalyst_name[:10]:<12}"
                f"{cond.anode[:13]:<15}"
                f"{cond.cathode[:13]:<15}"
                f"{cond.mode:<6}"
            )
            self.logger.info(row)
        
        self.logger.info("=" * 120)
    
    def log_footer(self):
        """记录日志尾部"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("Module 4 预测完成!")
        self.logger.info(f"日志文件: {self.log_file}")
        self.logger.info("=" * 80)
    
    def save_json_results(
        self,
        reaction_input: ReactionInput,
        results: List[PredictionResult]
    ):
        """保存JSON格式结果"""
        json_file = self.log_dir / f"module4_prediction_{self.timestamp}.json"
        
        output = {
            'timestamp': self.timestamp,
            'reaction_input': {
                'reactant_smiles': reaction_input.reactant_smiles,
                'product_smiles': reaction_input.product_smiles,
                'reaction_smiles': reaction_input.reaction_smiles
            },
            'predictions': [r.to_dict() for r in results]
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"JSON结果已保存: {json_file}")


# ============================================================================
# 主运行函数
# ============================================================================

def predict_reaction_conditions(
    reactant_smiles: Union[str, List[str]],
    product_smiles: str,
    model_path: str = 'models/best_gat_model.pt',
    vocab_path: str = 'processed/vocab.pkl',
    num_conditions: int = 5000,
    top_k: int = 10,
    log_dir: str = 'logs',
    save_json: bool = True
) -> List[PredictionResult]:
    """
    预测反应条件的便捷函数
    
    Args:
        reactant_smiles: 反应物SMILES（字符串或列表）
        product_smiles: 产物SMILES
        model_path: 模型路径
        vocab_path: 词典路径
        num_conditions: 候选条件数量（默认5000）
        top_k: 返回Top K条件（默认10）
        log_dir: 日志目录
        save_json: 是否保存JSON结果
        
    Returns:
        Top K预测结果列表
    """
    # 初始化日志记录器
    pred_logger = PredictionLogger(log_dir)
    
    # 处理输入
    if isinstance(reactant_smiles, str):
        reactant_smiles = [s.strip() for s in reactant_smiles.split('.') if s.strip()]
    
    # 创建反应输入
    reaction_input = ReactionInput(
        reactant_smiles=reactant_smiles,
        product_smiles=product_smiles
    )
    
    # 记录日志头部
    pred_logger.log_header(reaction_input)
    
    # 检查模型文件
    if not os.path.exists(model_path):
        pred_logger.logger.error(f"模型文件不存在: {model_path}")
        return []
    
    if not os.path.exists(vocab_path):
        pred_logger.logger.error(f"词典文件不存在: {vocab_path}")
        return []
    
    # 初始化预测器
    predictor = ReactionConditionPredictor(
        model_path=model_path,
        vocab_path=vocab_path,
        logger=pred_logger.logger
    )
    
    # 执行预测
    pred_logger.logger.info(f"正在从 {num_conditions} 条候选条件中预测...")
    results = predictor.predict_conditions(
        reaction_input=reaction_input,
        num_conditions=num_conditions,
        top_k=top_k,
        diversity_filter=True
    )
    
    if not results:
        pred_logger.logger.error("预测失败，未生成结果")
        return []
    
    # 记录结果
    pred_logger.log_results(results, num_conditions)
    pred_logger.log_summary_table(results)
    
    # 保存JSON
    if save_json:
        pred_logger.save_json_results(reaction_input, results)
    
    pred_logger.log_footer()
    
    return results


def predict_reaction_conditions_batched(
    reactant_smiles: Union[str, List[str]],
    product_smiles: str,
    model_path: str = 'models/best_gat_model.pt',
    vocab_path: str = 'processed/vocab.pkl',
    total_conditions: int = 10000000,  # 总条件数：1000万
    batch_size_conditions: int = 1000000,  # 每批100万
    top_k: int = 10,
    log_dir: str = 'logs',
    save_json: bool = True
) -> List[PredictionResult]:
    """
    分批预测最佳反应条件（大规模搜索版）
    
    策略：将总条件分成多个批次，每批选出最佳，最后汇总选Top K
    
    Args:
        reactant_smiles: 反应物SMILES
        product_smiles: 产物SMILES
        model_path: 模型路径
        vocab_path: 词典路径
        total_conditions: 总候选条件数（默认1000万）
        batch_size_conditions: 每批条件数（默认100万）
        top_k: 返回Top K条件
        log_dir: 日志目录
        save_json: 是否保存JSON结果
        
    Returns:
        Top K预测结果列表
    """
    # 初始化日志记录器
    pred_logger = PredictionLogger(log_dir)
    
    # 处理输入
    if isinstance(reactant_smiles, str):
        reactant_smiles = [s.strip() for s in reactant_smiles.split('.') if s.strip()]
    
    # 创建反应输入
    reaction_input = ReactionInput(
        reactant_smiles=reactant_smiles,
        product_smiles=product_smiles
    )
    
    # 记录日志头部
    pred_logger.log_header(reaction_input)
    
    # 检查模型文件
    if not os.path.exists(model_path):
        pred_logger.logger.error(f"模型文件不存在: {model_path}")
        return []
    
    if not os.path.exists(vocab_path):
        pred_logger.logger.error(f"词典文件不存在: {vocab_path}")
        return []
    
    # 初始化预测器
    predictor = ReactionConditionPredictor(
        model_path=model_path,
        vocab_path=vocab_path,
        logger=pred_logger.logger
    )
    
    # 执行分批预测
    num_batches = (total_conditions + batch_size_conditions - 1) // batch_size_conditions
    pred_logger.logger.info(f"━━━ 分批预测模式 ━━━")
    pred_logger.logger.info(f"总条件数: {total_conditions:,}")
    pred_logger.logger.info(f"批次数: {num_batches}")
    pred_logger.logger.info(f"每批条件数: {batch_size_conditions:,}")
    
    results = predictor.predict_conditions_batched(
        reaction_input=reaction_input,
        total_conditions=total_conditions,
        batch_size_conditions=batch_size_conditions,
        top_k=top_k,
        diversity_filter=True
    )
    
    if not results:
        pred_logger.logger.error("预测失败，未生成结果")
        return []
    
    # 记录结果
    pred_logger.log_results(results, total_conditions)
    pred_logger.log_summary_table(results)
    
    # 保存JSON
    if save_json:
        pred_logger.save_json_results(reaction_input, results)
    
    pred_logger.log_footer()
    
    return results


def format_results_table(results: List[PredictionResult]) -> str:
    """格式化结果为表格字符串"""
    lines = []
    lines.append("=" * 130)
    lines.append(f"{'Rank':<6}{'Yield':<10}{'Solvent':<15}{'Electrolyte':<15}{'Reagent':<12}{'Catalyst':<12}{'Anode':<15}{'Cathode':<15}{'Mode':<6}")
    lines.append("=" * 130)
    
    for result in results:
        cond = result.condition
        lines.append(
            f"{result.rank:<6}"
            f"{result.predicted_yield:.1f}%{'':<5}"
            f"{cond.solvent_name[:13]:<15}"
            f"{cond.electrolyte_name[:13]:<15}"
            f"{cond.reagent_name[:10]:<12}"
            f"{cond.catalyst_name[:10]:<12}"
            f"{cond.anode[:13]:<15}"
            f"{cond.cathode[:13]:<15}"
            f"{cond.mode:<6}"
        )
    
    lines.append("=" * 130)
    return "\n".join(lines)


# 注意: 主命令行入口在文件末尾的 main() 函数


# ============================================================================
# v4.0 新增: 基于原子映射SMILES的预测功能
# ============================================================================

@dataclass
class MappedReactionInput:
    """原子映射后的反应输入"""
    mapped_smiles: str              # 带原子映射的完整反应式 (reactants>>product)
    c1_atom_map: int                # 烯烃碳1的原子映射编号
    c2_atom_map: int                # 烯烃碳2的原子映射编号  
    conn1_atom_map: int             # 与c1连接的原子映射编号
    conn2_atom_map: int             # 与c2连接的原子映射编号
    
    def get_product_smiles(self) -> str:
        """提取产物SMILES"""
        if '>>' in self.mapped_smiles:
            return self.mapped_smiles.split('>>')[-1]
        return self.mapped_smiles
    
    def get_reactant_smiles(self) -> List[str]:
        """提取反应物SMILES列表"""
        if '>>' in self.mapped_smiles:
            reactants_part = self.mapped_smiles.split('>>')[0]
            return reactants_part.split('.')
        return []


class MappedReactionPredictor:
    """
    基于原子映射SMILES的反应条件预测器 v4.0
    
    支持用户直接输入:
    1. 原子映射后的反应式SMILES
    2. 核心原子的映射编号 (c1, c2, conn1, conn2)
    """
    
    def __init__(
        self,
        model_path: str = 'models/best_gat_model.pt',
        vocab_path: str = 'processed/vocab.pkl',
        chemical_space_file: str = 'processed/chemical_space.json',
        device: torch.device = None,
        logger: logging.Logger = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logger or logging.getLogger(__name__)
        self.chemical_space_file = chemical_space_file
        
        # 加载词典
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"词典文件不存在: {vocab_path}")
        self.vocab = ContextVocab.load(vocab_path)
        self.logger.info(f"词典已加载: {vocab_path}")
        
        # 加载模型
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        vocab_sizes = checkpoint.get('vocab_sizes', self.vocab.get_vocab_sizes())
        
        self.model = ElectrosynthGAT(
            node_in_dim=42,
            edge_dim=7,
            hidden_dim=128,
            num_gat_layers=3,
            num_heads=4,
            mol_feature_dim=32,
            vocab_sizes=vocab_sizes,
            dropout=0.2
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        self.logger.info(f"模型已加载: {model_path}")
        
        self.graph_builder = MolecularGraphBuilder()
    
    def map_to_index(self, mol: Chem.Mol, atom_map_num: int) -> int:
        """
        将原子映射编号转换为分子中的原子索引
        
        Args:
            mol: RDKit分子对象
            atom_map_num: 原子映射编号
            
        Returns:
            原子在分子中的索引，未找到返回-1
        """
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == atom_map_num:
                return atom.GetIdx()
        return -1
    
    def build_graph_from_mapped(
        self,
        mapped_input: MappedReactionInput
    ) -> Optional[Tuple[Data, List[int]]]:
        """
        从原子映射输入构建图
        
        Returns:
            (graph_data, core_indices) 或 None
        """
        product_smiles = mapped_input.get_product_smiles()
        
        # 解析产物分子
        product_mol = Chem.MolFromSmiles(product_smiles)
        if product_mol is None:
            self.logger.error(f"无法解析产物SMILES: {product_smiles}")
            return None
        
        # 构建分子图
        graph_result = self.graph_builder.smiles_to_graph(product_smiles)
        if graph_result is None:
            self.logger.error(f"无法构建分子图: {product_smiles}")
            return None
        
        node_features, edge_index, edge_attr, mol = graph_result
        num_nodes = node_features.size(0)
        
        # 将映射编号转换为原子索引
        c1_idx = self.map_to_index(mol, mapped_input.c1_atom_map)
        c2_idx = self.map_to_index(mol, mapped_input.c2_atom_map)
        conn1_idx = self.map_to_index(mol, mapped_input.conn1_atom_map)
        conn2_idx = self.map_to_index(mol, mapped_input.conn2_atom_map)
        
        self.logger.info(f"原子映射编号 -> 索引转换:")
        self.logger.info(f"  c1: 映射编号 {mapped_input.c1_atom_map} -> 索引 {c1_idx}")
        self.logger.info(f"  c2: 映射编号 {mapped_input.c2_atom_map} -> 索引 {c2_idx}")
        self.logger.info(f"  conn1: 映射编号 {mapped_input.conn1_atom_map} -> 索引 {conn1_idx}")
        self.logger.info(f"  conn2: 映射编号 {mapped_input.conn2_atom_map} -> 索引 {conn2_idx}")
        
        # 收集有效的核心原子索引
        core_indices = []
        for idx in [c1_idx, c2_idx, conn1_idx, conn2_idx]:
            if 0 <= idx < num_nodes:
                core_indices.append(idx)
            else:
                self.logger.warning(f"无效的原子索引: {idx}")
        
        if len(core_indices) < 3:
            self.logger.error(f"有效核心原子数不足: {len(core_indices)} (需要至少3个)")
            return None
        
        # 填充到4个
        core_indices_padded = core_indices[:4] + [-1] * (4 - len(core_indices[:4]))
        core_indices_tensor = torch.tensor(core_indices_padded, dtype=torch.long)
        
        core_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for idx in core_indices[:4]:
            if idx >= 0:
                core_mask[idx] = True
        
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            core_indices=core_indices_tensor,
            core_mask=core_mask,
            num_core_atoms=len(core_indices[:4])
        )
        
        return data, core_indices
    
    def encode_condition(self, data: Data, condition: ReactionCondition) -> Data:
        """将反应条件编码到图数据中"""
        # 试剂特征
        data.reagent_features = torch.tensor(
            get_molecule_global_features(condition.reagent_smiles, 32)
            if condition.reagent_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 溶剂特征
        data.solvent_features = torch.tensor(
            get_molecule_global_features(condition.solvent_smiles, 32)
            if condition.solvent_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 催化剂特征
        data.catalyst_features = torch.tensor(
            get_molecule_global_features(condition.catalyst_smiles, 32)
            if condition.catalyst_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 电解质特征
        data.electrolyte_features = torch.tensor(
            get_molecule_global_features(condition.electrolyte_smiles, 32)
            if condition.electrolyte_smiles else np.zeros(32, dtype=np.float32),
            dtype=torch.float
        )
        
        # 电极编码
        data.electrode_indices = self.vocab.encode_electrode(
            condition.anode, condition.cathode
        )
        
        # 模式编码
        data.mode_index = self.vocab.encode_mode(condition.mode)
        
        # 电化学参数向量
        data.echem_vector = torch.tensor([
            0.0,
            condition.current_density / 100.0,
            0.0,
            0.0
        ], dtype=torch.float)
        
        data.y = torch.tensor([0.0], dtype=torch.float)
        
        return data
    
    @torch.no_grad()
    def predict_batch(
        self,
        base_data: Data,
        conditions: List[ReactionCondition],
        batch_size: int = 64
    ) -> List[Tuple[ReactionCondition, float]]:
        """批量预测"""
        results = []
        
        for i in tqdm(range(0, len(conditions), batch_size), desc="预测反应条件"):
            batch_conditions = conditions[i:i + batch_size]
            
            batch_data = []
            for cond in batch_conditions:
                data = Data(
                    x=base_data.x.clone(),
                    edge_index=base_data.edge_index.clone(),
                    edge_attr=base_data.edge_attr.clone(),
                    core_indices=base_data.core_indices.clone(),
                    core_mask=base_data.core_mask.clone(),
                    num_core_atoms=base_data.num_core_atoms
                )
                data = self.encode_condition(data, cond)
                batch_data.append(data)
            
            batch = Batch.from_data_list(batch_data)
            batch = batch.to(self.device)
            
            preds = self.model(batch)
            preds = preds.cpu().numpy().flatten() * 100
            
            for cond, pred in zip(batch_conditions, preds):
                pred = float(max(0, min(100, pred)))
                results.append((cond, pred))
        
        return results
    
    def predict(
        self,
        mapped_input: MappedReactionInput,
        num_conditions: int = 5000,
        top_k: int = 10,
        diversity_filter: bool = True
    ) -> List[PredictionResult]:
        """
        执行条件预测
        
        Args:
            mapped_input: 原子映射后的反应输入
            num_conditions: 候选条件数量
            top_k: 返回Top K条件
            diversity_filter: 是否启用多样性过滤
            
        Returns:
            预测结果列表
        """
        # 构建图
        result = self.build_graph_from_mapped(mapped_input)
        if result is None:
            return []
        
        base_data, core_indices = result
        self.logger.info(f"产物图节点数: {base_data.x.size(0)}")
        self.logger.info(f"核心原子索引: {core_indices}")
        
        # 生成条件 - 使用260115化学空间
        generator = ConditionGenerator(chemical_space_file=self.chemical_space_file)
        self.logger.info(f"理论组合数: {generator.get_total_combinations()}")
        
        conditions = generator.generate_combinations(
            max_combinations=num_conditions,
            strategy='balanced'
        )
        self.logger.info(f"实际生成条件数: {len(conditions)}")
        
        # 批量预测
        all_results = self.predict_batch(base_data, conditions)
        
        # 排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        
        # 多样性筛选
        if diversity_filter:
            selected = self._diversity_selection(all_results, top_k)
        else:
            selected = all_results[:top_k]
        
        # 封装结果
        final_results = []
        for rank, (cond, pred_yield) in enumerate(selected, 1):
            result = PredictionResult(
                condition=cond,
                predicted_yield=pred_yield,
                rank=rank
            )
            final_results.append(result)
        
        return final_results
    
    def _diversity_selection(
        self,
        results: List[Tuple[ReactionCondition, float]],
        top_k: int
    ) -> List[Tuple[ReactionCondition, float]]:
        """多样性筛选"""
        selected = []
        seen_solvents = set()
        seen_electrolytes = set()
        seen_electrodes = set()
        
        for cond, pred in results:
            if len(selected) >= top_k:
                break
            
            solvent_key = cond.solvent_name
            electrolyte_key = cond.electrolyte_name
            electrode_key = f"{cond.anode}-{cond.cathode}"
            
            diversity_score = (
                (solvent_key not in seen_solvents) +
                (electrolyte_key not in seen_electrolytes) +
                (electrode_key not in seen_electrodes)
            )
            
            if len(selected) < top_k // 2:
                if diversity_score >= 1 or len(selected) == 0:
                    selected.append((cond, pred))
                    seen_solvents.add(solvent_key)
                    seen_electrolytes.add(electrolyte_key)
                    seen_electrodes.add(electrode_key)
            else:
                selected.append((cond, pred))
                seen_solvents.add(solvent_key)
                seen_electrolytes.add(electrolyte_key)
                seen_electrodes.add(electrode_key)
        
        if len(selected) < top_k:
            for cond, pred in results:
                if (cond, pred) not in selected:
                    selected.append((cond, pred))
                    if len(selected) >= top_k:
                        break
        
        return selected


def predict_from_mapped_smiles(
    mapped_smiles: str,
    c1_map: int,
    c2_map: int,
    conn1_map: int,
    conn2_map: int,
    model_path: str = 'models/best_gat_model.pt',
    vocab_path: str = 'processed/vocab.pkl',
    chemical_space_file: str = 'processed/chemical_space_260115.json',
    num_conditions: int = 5000,
    top_k: int = 10,
    log_dir: str = 'logs',
    save_json: bool = True
) -> List[PredictionResult]:
    """
    从原子映射SMILES预测反应条件的便捷函数
    
    Args:
        mapped_smiles: 带原子映射的反应式 (格式: reactants>>product)
        c1_map: 烯烃碳1的原子映射编号
        c2_map: 烯烃碳2的原子映射编号
        conn1_map: 与c1连接的新原子映射编号
        conn2_map: 与c2连接的新原子映射编号
        model_path: 模型路径
        vocab_path: 词典路径
        chemical_space_file: 化学空间文件路径
        num_conditions: 候选条件数量
        top_k: 返回Top K条件
        log_dir: 日志目录
        save_json: 是否保存JSON结果
        
    Returns:
        Top K预测结果列表
        
    Example:
        >>> results = predict_from_mapped_smiles(
        ...     mapped_smiles="[CH2:1]=[CH:2][CH3:3].[Br:4][CH3:5]>>[CH2:1]([Br:4])[CH:2]([CH3:5])[CH3:3]",
        ...     c1_map=1,  # 烯烃碳1
        ...     c2_map=2,  # 烯烃碳2  
        ...     conn1_map=4,  # 与c1连接的Br
        ...     conn2_map=5   # 与c2连接的CH3
        ... )
    """
    # 初始化日志
    pred_logger = PredictionLogger(log_dir)
    
    # 创建输入
    mapped_input = MappedReactionInput(
        mapped_smiles=mapped_smiles,
        c1_atom_map=c1_map,
        c2_atom_map=c2_map,
        conn1_atom_map=conn1_map,
        conn2_atom_map=conn2_map
    )
    
    # 记录输入信息
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info("Module 4: 基于原子映射的反应条件预测 (v4.0)")
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    pred_logger.logger.info("")
    pred_logger.logger.info("【反应输入】")
    pred_logger.logger.info(f"原子映射SMILES: {mapped_smiles}")
    pred_logger.logger.info(f"产物SMILES: {mapped_input.get_product_smiles()}")
    pred_logger.logger.info("")
    pred_logger.logger.info("【核心原子映射编号】")
    pred_logger.logger.info(f"  烯烃碳1 (c1): {c1_map}")
    pred_logger.logger.info(f"  烯烃碳2 (c2): {c2_map}")
    pred_logger.logger.info(f"  连接原子1 (conn1): {conn1_map}")
    pred_logger.logger.info(f"  连接原子2 (conn2): {conn2_map}")
    pred_logger.logger.info("")
    
    # 初始化预测器
    try:
        predictor = MappedReactionPredictor(
            model_path=model_path,
            vocab_path=vocab_path,
            chemical_space_file=chemical_space_file,
            logger=pred_logger.logger
        )
    except FileNotFoundError as e:
        pred_logger.logger.error(str(e))
        return []
    
    # 执行预测
    pred_logger.logger.info(f"正在从 {num_conditions} 条候选条件中预测...")
    results = predictor.predict(
        mapped_input=mapped_input,
        num_conditions=num_conditions,
        top_k=top_k,
        diversity_filter=True
    )
    
    if not results:
        pred_logger.logger.error("预测失败，未生成结果")
        return []
    
    # 记录结果
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info(f"【预测结果】从 {num_conditions} 条候选条件中筛选 Top {len(results)}")
    pred_logger.logger.info("=" * 80)
    
    for result in results:
        cond = result.condition
        pred_logger.logger.info("")
        pred_logger.logger.info(f"━━━━━━ 排名 #{result.rank} ━━━━━━")
        pred_logger.logger.info(f"预测产率: {result.predicted_yield:.1f}%")
        pred_logger.logger.info("")
        pred_logger.logger.info("【电极组合】")
        pred_logger.logger.info(f"  阳极: {cond.anode}")
        pred_logger.logger.info(f"  阴极: {cond.cathode}")
        pred_logger.logger.info("")
        pred_logger.logger.info("【溶剂】")
        pred_logger.logger.info(f"  名称: {cond.solvent_name}")
        pred_logger.logger.info(f"  SMILES: {cond.solvent_smiles}")
        pred_logger.logger.info("")
        pred_logger.logger.info("【电解质】")
        pred_logger.logger.info(f"  名称: {cond.electrolyte_name}")
        pred_logger.logger.info(f"  SMILES: {cond.electrolyte_smiles}")
        pred_logger.logger.info("")
        pred_logger.logger.info("【试剂】")
        pred_logger.logger.info(f"  名称: {cond.reagent_name}")
        pred_logger.logger.info(f"  SMILES: {cond.reagent_smiles if cond.reagent_smiles else 'N/A'}")
        pred_logger.logger.info("")
        pred_logger.logger.info("【催化剂】")
        pred_logger.logger.info(f"  名称: {cond.catalyst_name}")
        pred_logger.logger.info(f"  SMILES: {cond.catalyst_smiles if cond.catalyst_smiles else 'N/A'}")
        pred_logger.logger.info("")
        pred_logger.logger.info(f"【电化学模式】: {cond.mode}")
    
    # 汇总表格
    pred_logger.log_summary_table(results)
    
    # 保存JSON
    if save_json:
        json_file = pred_logger.log_dir / f"mapped_prediction_{pred_logger.timestamp}.json"
        output = {
            'timestamp': pred_logger.timestamp,
            'input': {
                'mapped_smiles': mapped_smiles,
                'product_smiles': mapped_input.get_product_smiles(),
                'core_atoms': {
                    'c1_map': c1_map,
                    'c2_map': c2_map,
                    'conn1_map': conn1_map,
                    'conn2_map': conn2_map
                }
            },
            'predictions': [r.to_dict() for r in results]
        }
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        pred_logger.logger.info(f"JSON结果已保存: {json_file}")
    
    pred_logger.log_footer()
    
    return results


def predict_from_mapped_smiles_batched(
    mapped_smiles: str,
    c1_map: int,
    c2_map: int,
    conn1_map: int,
    conn2_map: int,
    model_path: str = 'models/best_gat_model.pt',
    vocab_path: str = 'processed/vocab.pkl',
    chemical_space_file: str = 'processed/chemical_space.json',
    total_conditions: int = 10000000,     # 默认1000万条
    batch_size_conditions: int = 1000000,  # 每批100万条
    inference_batch_size: int = 128,       # 模型推理批大小
    top_k: int = 10,
    log_dir: str = 'logs',
    save_json: bool = True
) -> List[PredictionResult]:
    """
    从原子映射SMILES分批预测反应条件（大规模搜索版）
    
    策略:
    1. 将总条件分成多个批次（每批100万）
    2. 每批随机生成条件，预测后只保留该批最好的1条
    3. 最后从所有批次的冠军中选出Top K
    
    催化剂和试剂保持完整，不做精简
    
    Args:
        mapped_smiles: 带原子映射的反应式
        c1_map, c2_map: 烯烃碳的映射编号
        conn1_map, conn2_map: 连接原子的映射编号
        total_conditions: 总候选条件数（默认1000万）
        batch_size_conditions: 每批条件数（默认100万）
        top_k: 返回Top K条件
        
    Returns:
        Top K预测结果列表
    """
    import gc
    
    # 初始化日志
    pred_logger = PredictionLogger(log_dir)
    
    # 创建输入
    mapped_input = MappedReactionInput(
        mapped_smiles=mapped_smiles,
        c1_atom_map=c1_map,
        c2_atom_map=c2_map,
        conn1_atom_map=conn1_map,
        conn2_atom_map=conn2_map
    )
    
    # 记录输入信息
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info("Module 4: 基于原子映射的反应条件预测 (v4.0 - 分批模式)")
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    pred_logger.logger.info("")
    pred_logger.logger.info("【反应输入】")
    pred_logger.logger.info(f"原子映射SMILES: {mapped_smiles}")
    pred_logger.logger.info(f"产物SMILES: {mapped_input.get_product_smiles()}")
    pred_logger.logger.info("")
    pred_logger.logger.info("【核心原子映射编号】")
    pred_logger.logger.info(f"  烯烃碳1 (c1): {c1_map}")
    pred_logger.logger.info(f"  烯烃碳2 (c2): {c2_map}")
    pred_logger.logger.info(f"  连接原子1 (conn1): {conn1_map}")
    pred_logger.logger.info(f"  连接原子2 (conn2): {conn2_map}")
    pred_logger.logger.info("")
    
    # 初始化预测器
    try:
        predictor = MappedReactionPredictor(
            model_path=model_path,
            vocab_path=vocab_path,
            chemical_space_file=chemical_space_file,
            logger=pred_logger.logger
        )
    except FileNotFoundError as e:
        pred_logger.logger.error(str(e))
        return []
    
    # 解析反应，构建基础图
    pred_logger.logger.info("解析反应式...")
    result = predictor.build_graph_from_mapped(mapped_input)
    
    if result is None:
        pred_logger.logger.error("图构建失败")
        return []
    
    base_data, core_indices = result
    pred_logger.logger.info(f"产物图节点数: {base_data.x.size(0)}")
    pred_logger.logger.info(f"核心原子索引: {core_indices}")
    
    # 创建条件生成器（催化剂和试剂保持完整）
    generator = ConditionGenerator(chemical_space_file=chemical_space_file)
    total_theoretical = generator.get_total_combinations()
    
    # 计算批次数
    num_batches = (total_conditions + batch_size_conditions - 1) // batch_size_conditions
    
    pred_logger.logger.info("")
    pred_logger.logger.info("━━━ 分批预测配置 ━━━")
    pred_logger.logger.info(f"理论组合总数: {total_theoretical:,}")
    pred_logger.logger.info(f"本次预测条件数: {total_conditions:,}")
    pred_logger.logger.info(f"批次数: {num_batches}")
    pred_logger.logger.info(f"每批条件数: {batch_size_conditions:,}")
    pred_logger.logger.info("")
    
    # 存储每批的最佳结果
    batch_winners = []
    
    # 分批处理
    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size_conditions
        current_batch_size = min(batch_size_conditions, total_conditions - batch_start)
        
        pred_logger.logger.info(f"━━━ 批次 {batch_idx + 1}/{num_batches} ━━━")
        pred_logger.logger.info(f"生成 {current_batch_size:,} 个随机条件...")
        
        # 生成当前批次的条件（使用不同的随机种子）
        import random
        random.seed(42 + batch_idx * 1000)
        
        # 直接随机生成条件
        conditions = _generate_random_conditions_static(generator, current_batch_size, seed=42 + batch_idx * 1000)
        
        pred_logger.logger.info(f"开始预测...")
        
        # 批量预测
        batch_results = predictor.predict_batch(base_data, conditions, inference_batch_size)
        
        # 找出当前批次最好的
        if batch_results:
            best_cond, best_yield = max(batch_results, key=lambda x: x[1])
            batch_winners.append((best_cond, best_yield))
            pred_logger.logger.info(f"批次 {batch_idx + 1} 最佳: 产率 {best_yield:.1f}%, "
                                   f"电极: {best_cond.anode}/{best_cond.cathode}, "
                                   f"催化剂: {best_cond.catalyst_name[:20]}...")
        
        # 清理内存
        del conditions
        del batch_results
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    pred_logger.logger.info("")
    pred_logger.logger.info("━━━ 汇总所有批次冠军 ━━━")
    pred_logger.logger.info(f"共 {len(batch_winners)} 个批次冠军")
    
    # 排序所有批次冠军
    batch_winners.sort(key=lambda x: x[1], reverse=True)
    
    # 多样性筛选
    selected = _diversity_selection_static(batch_winners, top_k)
    
    # 封装结果
    results = []
    for rank, (cond, pred_yield) in enumerate(selected, 1):
        result = PredictionResult(
            condition=cond,
            predicted_yield=pred_yield,
            rank=rank
        )
        results.append(result)
    
    # 记录结果
    pred_logger.logger.info("=" * 80)
    pred_logger.logger.info(f"【最终结果】从 {total_conditions:,} 条中筛选 Top {len(results)}")
    pred_logger.logger.info("=" * 80)
    
    for result in results:
        cond = result.condition
        pred_logger.logger.info("")
        pred_logger.logger.info(f"━━━━━━ 排名 #{result.rank} ━━━━━━")
        pred_logger.logger.info(f"预测产率: {result.predicted_yield:.1f}%")
        pred_logger.logger.info(f"电极: {cond.anode} / {cond.cathode}")
        pred_logger.logger.info(f"溶剂: {cond.solvent_name}")
        pred_logger.logger.info(f"电解质: {cond.electrolyte_name}")
        pred_logger.logger.info(f"试剂: {cond.reagent_name}")
        pred_logger.logger.info(f"催化剂: {cond.catalyst_name}")
        pred_logger.logger.info(f"模式: {cond.mode}")
    
    # 汇总表格
    pred_logger.log_summary_table(results)
    
    # 保存JSON
    if save_json:
        json_file = pred_logger.log_dir / f"mapped_prediction_batched_{pred_logger.timestamp}.json"
        output = {
            'timestamp': pred_logger.timestamp,
            'mode': 'batched',
            'config': {
                'total_conditions': total_conditions,
                'batch_size': batch_size_conditions,
                'num_batches': num_batches
            },
            'input': {
                'mapped_smiles': mapped_smiles,
                'product_smiles': mapped_input.get_product_smiles(),
                'core_atoms': {
                    'c1_map': c1_map,
                    'c2_map': c2_map,
                    'conn1_map': conn1_map,
                    'conn2_map': conn2_map
                }
            },
            'predictions': [r.to_dict() for r in results]
        }
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        pred_logger.logger.info(f"JSON结果已保存: {json_file}")
    
    pred_logger.log_footer()
    
    return results


def _generate_random_conditions_static(generator: 'ConditionGenerator', num_conditions: int, seed: int = 42) -> List[ReactionCondition]:
    """静态方法：高效随机生成条件"""
    import random
    random.seed(seed)
    
    conditions = []
    seen = set()
    
    solvent_list = list(generator.solvents.items())
    electrolyte_list = list(generator.electrolytes.items())
    reagent_list = list(generator.reagents.items())
    catalyst_list = list(generator.catalysts.items())
    
    max_attempts = num_conditions * 3
    attempts = 0
    
    while len(conditions) < num_conditions and attempts < max_attempts:
        attempts += 1
        
        solv_name, solv_smiles = random.choice(solvent_list)
        elec_name, elec_smiles = random.choice(electrolyte_list)
        reag_name, reag_smiles = random.choice(reagent_list)
        cat_name, cat_smiles = random.choice(catalyst_list)
        anode = random.choice(generator.anodes)
        cathode = random.choice(generator.cathodes)
        mode = random.choice(generator.modes)
        
        key = (solv_name, elec_name, reag_name, cat_name, anode, cathode, mode)
        if key in seen:
            continue
        seen.add(key)
        
        condition = ReactionCondition(
            anode=anode,
            cathode=cathode,
            solvent_name=solv_name,
            solvent_smiles=solv_smiles,
            electrolyte_name=elec_name,
            electrolyte_smiles=elec_smiles,
            reagent_name=reag_name,
            reagent_smiles=reag_smiles,
            catalyst_name=cat_name,
            catalyst_smiles=cat_smiles,
            mode=mode
        )
        conditions.append(condition)
    
    return conditions


def _diversity_selection_static(results: List[Tuple[ReactionCondition, float]], top_k: int) -> List[Tuple[ReactionCondition, float]]:
    """静态方法：多样性筛选"""
    selected = []
    seen_solvents = set()
    seen_electrolytes = set()
    seen_electrodes = set()
    seen_reagents = set()
    seen_catalysts = set()
    
    for cond, pred in results:
        if len(selected) >= top_k:
            break
        
        solvent_key = cond.solvent_name
        electrolyte_key = cond.electrolyte_name
        electrode_key = f"{cond.anode}-{cond.cathode}"
        reagent_key = cond.reagent_name
        catalyst_key = cond.catalyst_name
        
        # 计算多样性分数
        diversity_score = (
            (solvent_key not in seen_solvents) +
            (electrolyte_key not in seen_electrolytes) +
            (electrode_key not in seen_electrodes) +
            (reagent_key not in seen_reagents) +
            (catalyst_key not in seen_catalysts)
        )
        
        # 前半部分优先多样性，后半部分优先产率
        if len(selected) < top_k // 2:
            if diversity_score >= 1 or len(selected) == 0:
                selected.append((cond, pred))
                seen_solvents.add(solvent_key)
                seen_electrolytes.add(electrolyte_key)
                seen_electrodes.add(electrode_key)
                seen_reagents.add(reagent_key)
                seen_catalysts.add(catalyst_key)
        else:
            selected.append((cond, pred))
            seen_solvents.add(solvent_key)
            seen_electrolytes.add(electrolyte_key)
            seen_electrodes.add(electrode_key)
            seen_reagents.add(reagent_key)
            seen_catalysts.add(catalyst_key)
    
    # 补充不足的部分
    if len(selected) < top_k:
        for cond, pred in results:
            if (cond, pred) not in selected:
                selected.append((cond, pred))
                if len(selected) >= top_k:
                    break
    
    return selected


def interactive_prediction():
    """
    交互式预测模式
    
    引导用户输入原子映射SMILES和核心原子编号
    """
    print("\n" + "=" * 70)
    print("  电化学反应条件预测系统 v4.0 - 交互模式")
    print("  基于原子映射SMILES的反应条件预测")
    print("=" * 70)
    
    while True:
        print("\n请输入反应信息 (输入 'q' 退出):\n")
        
        # 输入原子映射SMILES
        print("1. 原子映射后的反应式SMILES")
        print("   格式: reactants>>product (带原子映射编号)")
        print("   示例: [CH2:1]=[CH:2][Ph:3].[Br:4][Me:5]>>[CH2:1]([Br:4])[CH:2]([Me:5])[Ph:3]")
        mapped_smiles = input("   输入: ").strip()
        
        if mapped_smiles.lower() == 'q':
            print("\n退出程序。")
            break
        
        if not mapped_smiles or '>>' not in mapped_smiles:
            print("错误: 请输入有效的反应式SMILES (需包含 >>)")
            continue
        
        # 输入核心原子映射编号
        print("\n2. 核心原子的映射编号 (根据反应式中的 :数字 标记)")
        
        try:
            c1_map = int(input("   烯烃碳1 (c1) 的映射编号: ").strip())
            c2_map = int(input("   烯烃碳2 (c2) 的映射编号: ").strip())
            conn1_map = int(input("   与c1连接的原子 (conn1) 的映射编号: ").strip())
            conn2_map = int(input("   与c2连接的原子 (conn2) 的映射编号: ").strip())
        except ValueError:
            print("错误: 映射编号必须是整数")
            continue
        
        # 确认输入
        print("\n" + "-" * 50)
        print("确认输入信息:")
        print(f"  反应式: {mapped_smiles}")
        print(f"  c1映射编号: {c1_map}")
        print(f"  c2映射编号: {c2_map}")
        print(f"  conn1映射编号: {conn1_map}")
        print(f"  conn2映射编号: {conn2_map}")
        print("-" * 50)
        
        confirm = input("是否正确? (y/n): ").strip().lower()
        if confirm != 'y':
            print("已取消，请重新输入。")
            continue
        
        # 执行预测
        print("\n正在预测反应条件，请稍候...\n")
        
        try:
            results = predict_from_mapped_smiles(
                mapped_smiles=mapped_smiles,
                c1_map=c1_map,
                c2_map=c2_map,
                conn1_map=conn1_map,
                conn2_map=conn2_map
            )
            
            if results:
                print("\n" + "=" * 70)
                print("  预测完成! Top 10 推荐条件如下:")
                print("=" * 70)
                print(format_results_table(results))
            else:
                print("预测失败，请检查输入是否正确。")
                
        except Exception as e:
            print(f"预测过程中出错: {e}")
            import traceback
            traceback.print_exc()
        
        # 继续或退出
        cont = input("\n是否继续预测其他反应? (y/n): ").strip().lower()
        if cont != 'y':
            print("\n感谢使用! 再见。")
            break


# ============================================================================
# 扩展的命令行入口
# ============================================================================

def main():
    """扩展的命令行入口，支持多种预测模式"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='电化学反应条件预测系统 v4.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

1. 交互模式:
   python -m src.module4_inference --interactive

2. 基于反应物/产物预测:
   python -m src.module4_inference -r "C=C.Br" -p "CBrCC"

3. 基于原子映射SMILES预测:
   python -m src.module4_inference --mapped "[CH2:1]=[CH:2]>>[CH2:1][CH:2]" \\
       --c1 1 --c2 2 --conn1 3 --conn2 4
        """
    )
    
    # 模式选择
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='启用交互模式')
    
    # 原始模式参数
    parser.add_argument('--reactants', '-r', type=str,
                        help='反应物SMILES（用.分隔多个）')
    parser.add_argument('--product', '-p', type=str,
                        help='产物SMILES')
    
    # 原子映射模式参数
    parser.add_argument('--mapped', type=str,
                        help='原子映射后的反应式SMILES')
    parser.add_argument('--c1', type=int,
                        help='烯烃碳1的映射编号')
    parser.add_argument('--c2', type=int,
                        help='烯烃碳2的映射编号')
    parser.add_argument('--conn1', type=int,
                        help='与c1连接原子的映射编号')
    parser.add_argument('--conn2', type=int,
                        help='与c2连接原子的映射编号')
    
    # 通用参数
    parser.add_argument('--model', '-m', type=str, default='models/best_gat_model.pt',
                        help='模型路径')
    parser.add_argument('--vocab', '-v', type=str, default='processed/vocab.pkl',
                        help='词典路径')
    parser.add_argument('--space', '-s', type=str, default='processed/chemical_space.json',
                        help='化学空间文件路径 (默认使用260115_filtered_2数据生成的条件库)')
    parser.add_argument('--num-conditions', '-n', type=int, default=5000,
                        help='候选条件数量（普通模式）')
    parser.add_argument('--top-k', '-k', type=int, default=10,
                        help='返回Top K条件')
    parser.add_argument('--log-dir', '-l', type=str, default='logs',
                        help='日志目录')
    
    # 分批预测参数
    parser.add_argument('--batched', '-b', action='store_true',
                        help='启用分批预测模式（大规模搜索，避免内存溢出）')
    parser.add_argument('--total-conditions', '-t', type=int, default=10000000,
                        help='分批模式：总条件数（默认1000万）')
    parser.add_argument('--batch-size', '-bs', type=int, default=1000000,
                        help='分批模式：每批条件数（默认100万）')
    
    args = parser.parse_args()
    
    # 交互模式
    if args.interactive:
        interactive_prediction()
        return
    
    # 原子映射模式
    if args.mapped:
        if not all([args.c1, args.c2, args.conn1, args.conn2]):
            parser.error("使用 --mapped 时必须同时提供 --c1, --c2, --conn1, --conn2")
        
        if args.batched:
            # 分批预测模式
            results = predict_from_mapped_smiles_batched(
                mapped_smiles=args.mapped,
                c1_map=args.c1,
                c2_map=args.c2,
                conn1_map=args.conn1,
                conn2_map=args.conn2,
                model_path=args.model,
                vocab_path=args.vocab,
                chemical_space_file=args.space,
                total_conditions=args.total_conditions,
                batch_size_conditions=args.batch_size,
                top_k=args.top_k,
                log_dir=args.log_dir
            )
        else:
            # 普通预测模式
            results = predict_from_mapped_smiles(
                mapped_smiles=args.mapped,
                c1_map=args.c1,
                c2_map=args.c2,
                conn1_map=args.conn1,
                conn2_map=args.conn2,
                model_path=args.model,
                vocab_path=args.vocab,
                chemical_space_file=args.space,
                num_conditions=args.num_conditions,
                top_k=args.top_k,
                log_dir=args.log_dir
            )
        
        if results:
            print("\n" + format_results_table(results))
        return
    
    # 原始模式 (反应物+产物)
    if args.reactants and args.product:
        results = predict_reaction_conditions(
            reactant_smiles=args.reactants,
            product_smiles=args.product,
            model_path=args.model,
            vocab_path=args.vocab,
            num_conditions=args.num_conditions,
            top_k=args.top_k,
            log_dir=args.log_dir
        )
        
        if results:
            print("\n" + format_results_table(results))
        return
    
    # 默认进入交互模式
    interactive_prediction()


# 如果直接运行此模块
if __name__ == "__main__":
    main()
