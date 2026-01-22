"""
从数据文件中提取所有化学条件（溶剂、电解质、试剂、催化剂、电极）
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List

def is_valid_smiles(smiles: str) -> bool:
    """验证SMILES是否有效"""
    if not smiles or not isinstance(smiles, str):
        return False
    
    smiles = smiles.strip()
    
    # 空字符串
    if not smiles or smiles.lower() in ['null', 'none', '']:
        return False
    
    # 单个字符
    if len(smiles) == 1:
        return False
    
    # 无效关键词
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
    
    # 单个特殊符号
    single_chars = ['(', ')', '[', ']', '=', '#', '+', '-', '.', ',', '/', '\\']
    if len(smiles) == 1 and smiles in single_chars:
        return False
    
    # 必须包含字母或方括号
    has_letter_or_bracket = any(c.isalpha() or c in '[]' for c in smiles)
    if not has_letter_or_bracket:
        return False
    
    # 长度至少为2
    if len(smiles) < 2:
        return False
    
    return True

def extract_conditions_from_json(json_path: str) -> Dict[str, Set[str]]:
    """从单个JSON文件提取条件"""
    conditions = {
        'solvents': set(),
        'electrolytes': set(),
        'reagents': set(),
        'catalysts': set(),
        'anodes': set(),
        'cathodes': set(),
        'modes': set()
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
                    conditions['solvents'].add(smiles.strip())
        
        # 电解质
        echem_params = reaction.get('electrochemistry_params', {})
        electrolyte = echem_params.get('electrolyte', '')
        if electrolyte and electrolyte.strip() and is_valid_smiles(electrolyte.strip()):
            conditions['electrolytes'].add(electrolyte.strip())
        
        # 试剂
        reagents = reaction.get('reagents', {})
        if isinstance(reagents, dict):
            smiles_list = reagents.get('smiles', [])
            for smiles in smiles_list:
                if smiles and smiles.strip() and is_valid_smiles(smiles.strip()):
                    conditions['reagents'].add(smiles.strip())
        
        # 催化剂
        catalysts = reaction.get('catalysts', {})
        if isinstance(catalysts, dict):
            smiles_list = catalysts.get('smiles', [])
            for smiles in smiles_list:
                if smiles and smiles.strip() and is_valid_smiles(smiles.strip()):
                    conditions['catalysts'].add(smiles.strip())
        
        # 电极
        anode = echem_params.get('anode', '')
        if anode and anode.strip():
            conditions['anodes'].add(anode.strip().lower())
        
        cathode = echem_params.get('cathode', '')
        if cathode and cathode.strip():
            conditions['cathodes'].add(cathode.strip().lower())
        
        # 模式
        mode = echem_params.get('mode', '')
        if mode and mode.strip():
            conditions['modes'].add(mode.strip())
    
    return conditions


def extract_all_conditions(data_dir: str) -> Dict[str, Set[str]]:
    """从所有JSON文件提取条件"""
    all_conditions = {
        'solvents': set(),
        'electrolytes': set(),
        'reagents': set(),
        'catalysts': set(),
        'anodes': set(),
        'cathodes': set(),
        'modes': set()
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


def generate_python_code(conditions: Dict[str, Set[str]]) -> str:
    """生成Python代码"""
    lines = []
    
    # 溶剂
    lines.append("SOLVENT_LIBRARY = {")
    solvents_sorted = sorted(conditions['solvents'])
    for i, smiles in enumerate(solvents_sorted):
        # 尝试生成一个简单的名称
        name = f"solvent_{i+1}"
        if 'CC#N' in smiles:
            name = "MeCN"
        elif 'ClCCl' in smiles:
            name = "DCM"
        elif 'CN(C)C=O' in smiles:
            name = "DMF"
        elif 'CS(=O)C' in smiles:
            name = "DMSO"
        elif 'C1CCOC1' in smiles:
            name = "THF"
        elif 'CO' in smiles and len(smiles) <= 3:
            name = "MeOH"
        elif 'CCO' in smiles and len(smiles) <= 4:
            name = "EtOH"
        elif 'O' == smiles:
            name = "H2O"
        elif 'CC(=O)C' in smiles:
            name = "Acetone"
        elif 'OC(C(F)(F)F)C(F)(F)F' in smiles:
            name = "HFIP"
        elif 'OCC(F)(F)F' in smiles:
            name = "TFE"
        elif 'ClCCCl' in smiles:
            name = "DCE"
        elif 'CCOC(=O)C' in smiles:
            name = "EtOAc"
        elif 'Cc1ccccc1' in smiles:
            name = "Toluene"
        elif 'C1COCCO1' in smiles:
            name = "Dioxane"
        
        lines.append(f"    '{name}': '{smiles}',")
    lines.append("}")
    lines.append("")
    
    # 电解质
    lines.append("ELECTROLYTE_LIBRARY = {")
    electrolytes_sorted = sorted(conditions['electrolytes'])
    for i, smiles in enumerate(electrolytes_sorted):
        name = f"electrolyte_{i+1}"
        if '[Na+].[I-]' in smiles:
            name = "NaI"
        elif '[Li+].[O-][Cl](=O)(=O)=O' in smiles:
            name = "LiClO4"
        elif 'CCCC[N+]' in smiles and '[B-](F)(F)(F)F' in smiles:
            name = "TBABF4"
        elif 'CCCC[N+]' in smiles and '[O-][Cl](=O)(=O)=O' in smiles:
            name = "TBAClO4"
        elif 'CCCC[N+]' in smiles and '[P-](F)(F)(F)(F)(F)F' in smiles:
            name = "TBAPF6"
        elif 'CC[N+]' in smiles and '[B-](F)(F)(F)F' in smiles:
            name = "Et4NBF4"
        elif '[K+].[Br-]' in smiles:
            name = "KBr"
        elif '[Na+].[Br-]' in smiles:
            name = "NaBr"
        elif '[Na+].CC(C)(C)C([O-])=O' in smiles:
            name = "NaPiv"
        elif '[Li+].[Br-]' in smiles:
            name = "LiBr"
        elif '[K+].[I-]' in smiles:
            name = "KI"
        elif '[NH4+].[Cl-]' in smiles:
            name = "NH4Cl"
        elif 'CC[N+]' in smiles and '[O-][Cl](=O)(=O)=O' in smiles:
            name = "Et4NClO4"
        elif 'CCCC[N+]' in smiles and 'CC([O-])=O' in smiles:
            name = "Bu4NOAc"
        
        lines.append(f"    '{name}': '{smiles}',")
    lines.append("}")
    lines.append("")
    
    # 试剂
    lines.append("REAGENT_LIBRARY = {")
    reagents_sorted = sorted(conditions['reagents'])
    for i, smiles in enumerate(reagents_sorted):
        name = f"reagent_{i+1}"
        if 'OC(C(F)(F)F)C(F)(F)F' in smiles:
            name = "HFIP"
        elif 'OCC(F)(F)F' in smiles:
            name = "TFE"
        elif 'CC(=O)O' in smiles and len(smiles) <= 10:
            name = "AcOH"
        elif 'OC(=O)C(F)(F)F' in smiles:
            name = "TFA"
        elif 'CCN(CC)CC' in smiles:
            name = "Et3N"
        elif 'CC(C)N(C(C)C)CC' in smiles:
            name = "DIPEA"
        elif 'c1ccncc1' in smiles:
            name = "Pyridine"
        elif 'C1CN=C2N1CCCC2' in smiles:
            name = "DBU"
        elif '[K+].[K+].[O-]C([O-])=O' in smiles:
            name = "K2CO3"
        elif '[Na+].CC([O-])=O' in smiles:
            name = "NaOAc"
        elif 'CC1(C)CCCC(C)(C)N1[O]' in smiles:
            name = "TEMPO"
        
        lines.append(f"    '{name}': '{smiles}',")
    lines.append("}")
    lines.append("")
    
    # 催化剂
    lines.append("CATALYST_LIBRARY = {")
    catalysts_sorted = sorted(conditions['catalysts'])
    for i, smiles in enumerate(catalysts_sorted):
        name = f"catalyst_{i+1}"
        if 'CC(=O)[O-].CC(=O)[O-].[Co+2]' in smiles:
            name = "Co(OAc)2"
        elif 'C1=C(C(=C(C=N1)Cl)Cl)Cl' in smiles:
            name = "2,4,6-Trichloropyridine"
        elif '[Ni+2].[Cl-].[Cl-]' in smiles:
            name = "NiCl2"
        elif '[Fe+3].[Cl-].[Cl-].[Cl-]' in smiles:
            name = "FeCl3"
        elif '[Cu+].[I-]' in smiles:
            name = "CuI"
        elif '[Cu+2].[Br-].[Br-]' in smiles:
            name = "CuBr2"
        elif '[Zn+2].[Cl-].[Cl-]' in smiles:
            name = "ZnCl2"
        elif '[Mn+4].[O-2].[O-2]' in smiles:
            name = "MnO2"
        elif 'II' == smiles:
            name = "I2"
        elif '[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1' in smiles:
            name = "Ferrocene"
        elif 'CC(=O)O[Pd]OC(=O)C' in smiles:
            name = "Pd(OAc)2"
        
        lines.append(f"    '{name}': '{smiles}',")
    lines.append("}")
    lines.append("")
    
    # 电极
    lines.append("ANODE_MATERIALS = [")
    anodes_sorted = sorted(conditions['anodes'])
    for anode in anodes_sorted:
        lines.append(f"    '{anode}',")
    lines.append("]")
    lines.append("")
    
    lines.append("CATHODE_MATERIALS = [")
    cathodes_sorted = sorted(conditions['cathodes'])
    for cathode in cathodes_sorted:
        lines.append(f"    '{cathode}',")
    lines.append("]")
    lines.append("")
    
    # 模式
    lines.append("ECHEM_MODES = [")
    modes_sorted = sorted(conditions['modes'])
    for mode in modes_sorted:
        lines.append(f"    '{mode}',")
    lines.append("]")
    
    return "\n".join(lines)


if __name__ == "__main__":
    data_dir = "data/260115_filtered_2"
    
    print("=" * 60)
    print("提取化学条件")
    print("=" * 60)
    
    conditions = extract_all_conditions(data_dir)
    
    print("\n" + "=" * 60)
    print("统计结果:")
    print("=" * 60)
    print(f"溶剂数量: {len(conditions['solvents'])}")
    print(f"电解质数量: {len(conditions['electrolytes'])}")
    print(f"试剂数量: {len(conditions['reagents'])}")
    print(f"催化剂数量: {len(conditions['catalysts'])}")
    print(f"阳极材料数量: {len(conditions['anodes'])}")
    print(f"阴极材料数量: {len(conditions['cathodes'])}")
    print(f"电化学模式数量: {len(conditions['modes'])}")
    
    # 生成Python代码
    code = generate_python_code(conditions)
    
    # 保存到文件
    output_file = "scripts/extracted_conditions.py"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(code)
    
    print(f"\n已保存到: {output_file}")
    
    # 打印前10个催化剂
    print("\n前10个催化剂SMILES:")
    for i, cat in enumerate(sorted(conditions['catalysts'])[:10], 1):
        print(f"  {i}. {cat}")

