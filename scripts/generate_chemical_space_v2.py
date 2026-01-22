"""
=============================================================================
从260115_filtered_2数据中提取完整的电化学反应条件库
=============================================================================
功能:
1. 遍历260115_filtered_2文件夹中的所有JSON文件
2. 提取所有唯一的溶剂、电解质、试剂、催化剂、电极材料
3. 生成完整的化学空间JSON文件
4. 支持电流条件的提取

输出文件: processed/chemical_space_260115.json
"""

import os
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Any, Optional
import re


def normalize_smiles(smiles: str) -> str:
    """标准化SMILES字符串"""
    if not smiles:
        return ""
    return smiles.strip()


def normalize_electrode(electrode: str) -> str:
    """标准化电极材料名称"""
    if not electrode:
        return ""
    # 转小写并去除多余空格
    electrode = electrode.lower().strip()
    # 统一一些常见的变体
    electrode = re.sub(r'\s+', ' ', electrode)
    return electrode


def extract_chemical_space_from_file(json_path: str) -> Dict[str, Any]:
    """
    从单个JSON文件中提取化学空间
    
    Returns:
        {
            'solvents': {smiles: count},
            'electrolytes': {smiles: count},
            'reagents': {smiles: count},
            'catalysts': {smiles: count},
            'anodes': {name: count},
            'cathodes': {name: count},
            'modes': {mode: count},
            'currents': {current: count},
            'current_densities': {density: count}
        }
    """
    result = {
        'solvents': defaultdict(int),
        'electrolytes': defaultdict(int),
        'reagents': defaultdict(int),
        'catalysts': defaultdict(int),
        'anodes': defaultdict(int),
        'cathodes': defaultdict(int),
        'modes': defaultdict(int),
        'currents': defaultdict(int),
        'current_densities': defaultdict(int)
    }
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    reactions = data.get('reactions', [])
    
    for rxn in reactions:
        # 溶剂
        solvents = rxn.get('solvents', {}).get('smiles', [])
        for smiles in solvents:
            smiles = normalize_smiles(smiles)
            if smiles:
                result['solvents'][smiles] += 1
        
        # 试剂
        reagents = rxn.get('reagents', {}).get('smiles', [])
        for smiles in reagents:
            smiles = normalize_smiles(smiles)
            if smiles:
                result['reagents'][smiles] += 1
        
        # 催化剂
        catalysts = rxn.get('catalysts', {}).get('smiles', [])
        for smiles in catalysts:
            smiles = normalize_smiles(smiles)
            if smiles:
                result['catalysts'][smiles] += 1
        
        # 电化学参数
        echem = rxn.get('electrochemistry_params', {})
        
        # 电解质
        electrolyte = echem.get('electrolyte', '')
        electrolyte = normalize_smiles(electrolyte)
        if electrolyte:
            result['electrolytes'][electrolyte] += 1
        
        # 阳极
        anode = echem.get('anode', '')
        anode = normalize_electrode(anode)
        if anode:
            result['anodes'][anode] += 1
        
        # 阴极
        cathode = echem.get('cathode', '')
        cathode = normalize_electrode(cathode)
        if cathode:
            result['cathodes'][cathode] += 1
        
        # 模式
        mode = echem.get('mode', '')
        if mode:
            result['modes'][mode] += 1
        
        # 电流
        current = echem.get('current', '')
        if current:
            result['currents'][str(current)] += 1
        
        # 电流密度
        current_density = echem.get('current_density')
        if current_density is not None:
            result['current_densities'][str(current_density)] += 1
    
    return result


def merge_chemical_spaces(spaces: List[Dict[str, Any]]) -> Dict[str, Any]:
    """合并多个化学空间"""
    merged = {
        'solvents': defaultdict(int),
        'electrolytes': defaultdict(int),
        'reagents': defaultdict(int),
        'catalysts': defaultdict(int),
        'anodes': defaultdict(int),
        'cathodes': defaultdict(int),
        'modes': defaultdict(int),
        'currents': defaultdict(int),
        'current_densities': defaultdict(int)
    }
    
    for space in spaces:
        for key in merged.keys():
            for item, count in space.get(key, {}).items():
                merged[key][item] += count
    
    return merged


def build_chemical_space_json(
    data_dir: str,
    output_path: str,
    min_count: int = 1
) -> Dict[str, Any]:
    """
    构建完整的化学空间JSON文件
    
    Args:
        data_dir: 数据目录 (260115_filtered_2)
        output_path: 输出JSON文件路径
        min_count: 最小出现次数阈值
        
    Returns:
        化学空间字典
    """
    data_path = Path(data_dir)
    
    # 收集所有JSON文件
    json_files = list(data_path.glob('*.json'))
    print(f"找到 {len(json_files)} 个JSON文件")
    
    # 提取化学空间
    all_spaces = []
    for json_file in json_files:
        print(f"处理: {json_file.name}")
        space = extract_chemical_space_from_file(str(json_file))
        all_spaces.append(space)
    
    # 合并
    merged = merge_chemical_spaces(all_spaces)
    
    # 构建输出格式
    output = {
        'source': str(data_dir),
        'description': '从260115_filtered_2数据中提取的完整电化学反应条件库',
        'statistics': {},
        'solvents': {},
        'electrolytes': {},
        'reagents': {},
        'catalysts': {},
        'anodes': [],
        'cathodes': [],
        'modes': [],
        'current_conditions': {
            'currents': [],
            'current_densities': []
        }
    }
    
    # 溶剂 - 按出现次数排序
    sorted_solvents = sorted(merged['solvents'].items(), key=lambda x: x[1], reverse=True)
    for i, (smiles, count) in enumerate(sorted_solvents, 1):
        if count >= min_count:
            output['solvents'][f'solvent_{i}'] = smiles
    output['statistics']['solvents'] = len(output['solvents'])
    
    # 电解质
    sorted_electrolytes = sorted(merged['electrolytes'].items(), key=lambda x: x[1], reverse=True)
    for i, (smiles, count) in enumerate(sorted_electrolytes, 1):
        if count >= min_count:
            output['electrolytes'][f'electrolyte_{i}'] = smiles
    output['statistics']['electrolytes'] = len(output['electrolytes'])
    
    # 试剂
    sorted_reagents = sorted(merged['reagents'].items(), key=lambda x: x[1], reverse=True)
    for i, (smiles, count) in enumerate(sorted_reagents, 1):
        if count >= min_count:
            output['reagents'][f'reagent_{i}'] = smiles
    output['statistics']['reagents'] = len(output['reagents'])
    
    # 催化剂
    sorted_catalysts = sorted(merged['catalysts'].items(), key=lambda x: x[1], reverse=True)
    for i, (smiles, count) in enumerate(sorted_catalysts, 1):
        if count >= min_count:
            output['catalysts'][f'catalyst_{i}'] = smiles
    output['statistics']['catalysts'] = len(output['catalysts'])
    
    # 阳极
    sorted_anodes = sorted(merged['anodes'].items(), key=lambda x: x[1], reverse=True)
    output['anodes'] = [name for name, count in sorted_anodes if count >= min_count]
    output['statistics']['anodes'] = len(output['anodes'])
    
    # 阴极
    sorted_cathodes = sorted(merged['cathodes'].items(), key=lambda x: x[1], reverse=True)
    output['cathodes'] = [name for name, count in sorted_cathodes if count >= min_count]
    output['statistics']['cathodes'] = len(output['cathodes'])
    
    # 模式
    sorted_modes = sorted(merged['modes'].items(), key=lambda x: x[1], reverse=True)
    output['modes'] = [mode for mode, count in sorted_modes if count >= min_count]
    output['statistics']['modes'] = len(output['modes'])
    
    # 电流条件
    sorted_currents = sorted(merged['currents'].items(), key=lambda x: x[1], reverse=True)
    output['current_conditions']['currents'] = [
        {'value': val, 'count': count} 
        for val, count in sorted_currents if count >= min_count
    ]
    
    sorted_densities = sorted(merged['current_densities'].items(), key=lambda x: x[1], reverse=True)
    output['current_conditions']['current_densities'] = [
        {'value': val, 'count': count}
        for val, count in sorted_densities if count >= min_count
    ]
    
    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n化学空间已保存到: {output_path}")
    print(f"\n统计信息:")
    for key, value in output['statistics'].items():
        print(f"  {key}: {value}")
    
    return output


def main():
    """主函数"""
    # 设置路径
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / '260115_filtered_2'
    output_path = project_root / 'processed' / 'chemical_space_260115.json'
    
    print("=" * 60)
    print("从260115_filtered_2数据中提取电化学反应条件库")
    print("=" * 60)
    print(f"数据目录: {data_dir}")
    print(f"输出文件: {output_path}")
    print()
    
    # 构建化学空间
    space = build_chemical_space_json(
        str(data_dir),
        str(output_path),
        min_count=1
    )
    
    print("\n完成!")


if __name__ == '__main__':
    main()

