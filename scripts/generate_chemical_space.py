"""
从数据文件中提取化学条件并生成化学空间表
电解质：前90种
催化剂：前150种
溶剂、试剂、电极：全部
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Set, List

def is_valid_smiles(smiles: str) -> bool:
    """验证SMILES是否有效"""
    if not smiles or not isinstance(smiles, str):
        return False
    
    smiles = smiles.strip()
    
    if not smiles or smiles.lower() in ['null', 'none', '']:
        return False
    
    if len(smiles) == 1:
        return False
    
    invalid_keywords = [
        'tetrabutylammonium', 'polysorbate', 'aqueous', 'ionic', 
        'recyclable', 'phosphate', 'null', 'none', 'unknown',
        'tetraethylammonium', 'triethylamine', 'tba', 'tea',
        'bu4nbf4', 'liclo4', 'nabr', 'nacl', 'kbr', 'ki'
    ]
    smiles_lower = smiles.lower()
    for keyword in invalid_keywords:
        if smiles_lower == keyword or f' {keyword} ' in f' {smiles_lower} ':
            return False
    
    single_chars = ['(', ')', '[', ']', '=', '#', '+', '-', '.', ',', '/', '\\']
    if len(smiles) == 1 and smiles in single_chars:
        return False
    
    has_letter_or_bracket = any(c.isalpha() or c in '[]' for c in smiles)
    if not has_letter_or_bracket:
        return False
    
    if len(smiles) < 2:
        return False
    
    return True


def extract_conditions_from_json(json_path: str) -> Dict[str, List]:
    """从单个JSON文件提取条件，返回列表（保留重复以统计频率）"""
    conditions = {
        'solvents': [],
        'electrolytes': [],
        'reagents': [],
        'catalysts': [],
        'anodes': [],
        'cathodes': [],
        'modes': []
    }
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    reactions = data.get('reactions', [])
    
    for reaction in reactions:
        # 溶剂
        solvents = reaction.get('solvents', {})
        if isinstance(solvents, dict):
            smiles_list = solvents.get('smiles', [])
            for smiles in smiles_list:
                if smiles and smiles.strip() and is_valid_smiles(smiles.strip()):
                    conditions['solvents'].append(smiles.strip())
        
        # 电解质
        echem_params = reaction.get('electrochemistry_params', {})
        electrolyte = echem_params.get('electrolyte', '')
        if electrolyte and electrolyte.strip() and is_valid_smiles(electrolyte.strip()):
            conditions['electrolytes'].append(electrolyte.strip())
        
        # 试剂
        reagents = reaction.get('reagents', {})
        if isinstance(reagents, dict):
            smiles_list = reagents.get('smiles', [])
            for smiles in smiles_list:
                if smiles and smiles.strip() and is_valid_smiles(smiles.strip()):
                    conditions['reagents'].append(smiles.strip())
        
        # 催化剂
        catalysts = reaction.get('catalysts', {})
        if isinstance(catalysts, dict):
            smiles_list = catalysts.get('smiles', [])
            for smiles in smiles_list:
                if smiles and smiles.strip() and is_valid_smiles(smiles.strip()):
                    conditions['catalysts'].append(smiles.strip())
        
        # 电极
        anode = echem_params.get('anode', '')
        if anode and anode.strip():
            conditions['anodes'].append(anode.strip().lower())
        
        cathode = echem_params.get('cathode', '')
        if cathode and cathode.strip():
            conditions['cathodes'].append(cathode.strip().lower())
        
        # 模式
        mode = echem_params.get('mode', '')
        if mode and mode.strip():
            conditions['modes'].append(mode.strip())
    
    return conditions


def extract_all_conditions(data_dir: str) -> Dict[str, Counter]:
    """从所有JSON文件提取条件，按频率排序"""
    all_conditions = {
        'solvents': Counter(),
        'electrolytes': Counter(),
        'reagents': Counter(),
        'catalysts': Counter(),
        'anodes': Counter(),
        'cathodes': Counter(),
        'modes': Counter()
    }
    
    data_path = Path(data_dir)
    json_files = sorted(data_path.glob('*.json'))
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    for json_file in json_files:
        print(f"处理: {json_file.name}")
        conditions = extract_conditions_from_json(str(json_file))
        
        for key in all_conditions:
            all_conditions[key].update(conditions[key])
    
    return all_conditions


def generate_chemical_space_table(
    conditions: Dict[str, Counter],
    electrolyte_top_n: int = 90,
    catalyst_top_n: int = 150
) -> Dict[str, Dict[str, str]]:
    """生成化学空间表"""
    chemical_space = {}
    
    # 溶剂：全部（去重）
    solvents = list(dict.fromkeys(conditions['solvents'].keys()))  # 保持顺序
    chemical_space['solvents'] = {f'solvent_{i+1}': s for i, s in enumerate(solvents)}
    
    # 电解质：前90种（按频率）
    electrolytes = [item[0] for item in conditions['electrolytes'].most_common(electrolyte_top_n)]
    chemical_space['electrolytes'] = {f'electrolyte_{i+1}': e for i, e in enumerate(electrolytes)}
    
    # 试剂：全部（去重）
    reagents = list(dict.fromkeys(conditions['reagents'].keys()))
    chemical_space['reagents'] = {f'reagent_{i+1}': r for i, r in enumerate(reagents)}
    
    # 催化剂：前150种（按频率）
    catalysts = [item[0] for item in conditions['catalysts'].most_common(catalyst_top_n)]
    chemical_space['catalysts'] = {f'catalyst_{i+1}': c for i, c in enumerate(catalysts)}
    
    # 电极：全部（去重）
    anodes = list(dict.fromkeys(conditions['anodes'].keys()))
    chemical_space['anodes'] = anodes
    
    cathodes = list(dict.fromkeys(conditions['cathodes'].keys()))
    chemical_space['cathodes'] = cathodes
    
    # 模式：全部（去重）
    modes = list(dict.fromkeys(conditions['modes'].keys()))
    chemical_space['modes'] = modes
    
    return chemical_space


if __name__ == "__main__":
    data_dir = "data/260115_filtered_2"
    output_file = "processed/chemical_space.json"
    
    print("=" * 60)
    print("生成化学空间表")
    print("=" * 60)
    
    # 提取所有条件
    conditions = extract_all_conditions(data_dir)
    
    print("\n" + "=" * 60)
    print("统计结果（按频率）:")
    print("=" * 60)
    print(f"溶剂总数: {len(conditions['solvents'])}")
    print(f"电解质总数: {len(conditions['electrolytes'])}")
    print(f"试剂总数: {len(conditions['reagents'])}")
    print(f"催化剂总数: {len(conditions['catalysts'])}")
    print(f"阳极材料总数: {len(conditions['anodes'])}")
    print(f"阴极材料总数: {len(conditions['cathodes'])}")
    print(f"电化学模式总数: {len(conditions['modes'])}")
    
    # 生成化学空间表
    chemical_space = generate_chemical_space_table(
        conditions,
        electrolyte_top_n=90,
        catalyst_top_n=150
    )
    
    # 保存到JSON文件
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chemical_space, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 化学空间表已保存: {output_file}")
    print(f"\n包含:")
    print(f"  溶剂: {len(chemical_space['solvents'])} 种")
    print(f"  电解质: {len(chemical_space['electrolytes'])} 种（前90）")
    print(f"  试剂: {len(chemical_space['reagents'])} 种")
    print(f"  催化剂: {len(chemical_space['catalysts'])} 种（前150）")
    print(f"  阳极材料: {len(chemical_space['anodes'])} 种")
    print(f"  阴极材料: {len(chemical_space['cathodes'])} 种")
    print(f"  电化学模式: {len(chemical_space['modes'])} 种")
    
    # 显示前10个最常用的催化剂
    print("\n前10个最常用的催化剂:")
    for i, (cat, count) in enumerate(conditions['catalysts'].most_common(10), 1):
        print(f"  {i}. {cat[:60]}... (出现 {count} 次)")

