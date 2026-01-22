#!/usr/bin/env python3
"""
分析并清洗 reagents 字段中与 electrolyte 重复但未参与反应的物质

逻辑：
1. 检查 reagents 中的物质是否与 electrolyte 重复
2. 如果重复，检查该 reagent 的 SMILES 中的原子是否在 mapped_smiles 中被标记
3. 并且检查这些标记的原子是否出现在 connections_c1 或 connections_c2 中
4. 如果参与了反应，保留；如果没有参与，删除
"""

import json
import re
from datetime import datetime
from pathlib import Path
from collections import defaultdict


def extract_atom_mappings_from_smiles(smiles: str) -> dict:
    """
    从 SMILES 中提取原子映射信息
    返回: {原子映射编号: 原子符号}
    例如: "[I-:14]" -> {14: "I-"}
    """
    if not smiles:
        return {}
    
    # 匹配 [原子:编号] 模式
    pattern = r'\[([^\]]+):(\d+)\]'
    matches = re.findall(pattern, smiles)
    
    atom_mappings = {}
    for atom, num in matches:
        atom_mappings[int(num)] = atom
    
    return atom_mappings


def get_smiles_atoms(smiles: str) -> set:
    """
    从 SMILES 中提取所有原子符号（不含映射编号）
    """
    if not smiles:
        return set()
    
    atoms = set()
    # 匹配方括号内的原子
    bracket_pattern = r'\[([A-Za-z][a-z]?[\+\-]?\d*)\]'
    for match in re.finditer(bracket_pattern, smiles):
        atom = match.group(1)
        # 移除电荷和数字
        atom_base = re.sub(r'[\+\-\d]', '', atom)
        atoms.add(atom_base)
    
    # 匹配简单原子
    simple_pattern = r'(?<![a-z])([BCNOPSFI]|Cl|Br|Se)(?![a-z])'
    for match in re.finditer(simple_pattern, smiles):
        atoms.add(match.group(1))
    
    return atoms


def check_reagent_participation(reagent_smiles: str, mapped_smiles: str, 
                                connections_c1: list, connections_c2: list) -> dict:
    """
    检查 reagent 是否参与了反应
    
    返回:
    {
        "participates": bool,
        "reason": str,
        "matched_atoms": list,  # 在 mapped_smiles 中找到的标记原子
        "in_connections": list  # 出现在 connections 中的原子编号
    }
    """
    result = {
        "participates": False,
        "reason": "",
        "matched_atoms": [],
        "in_connections": []
    }
    
    if not reagent_smiles or not mapped_smiles:
        result["reason"] = "缺少必要的 SMILES 信息"
        return result
    
    # 提取 mapped_smiles 中的原子映射
    atom_mappings = extract_atom_mappings_from_smiles(mapped_smiles)
    
    # 获取 reagent 中的原子类型
    reagent_atoms = get_smiles_atoms(reagent_smiles)
    
    # 合并 connections
    all_connections = set(connections_c1 or []) | set(connections_c2 or [])
    
    # 检查 reagent 中的原子是否在 mapped_smiles 中被标记
    # 并且这个标记是否出现在 connections 中
    for atom_num, atom_symbol in atom_mappings.items():
        atom_base = re.sub(r'[\+\-\d]', '', atom_symbol)
        if atom_base in reagent_atoms:
            result["matched_atoms"].append({
                "atom_num": atom_num,
                "atom_symbol": atom_symbol
            })
            if atom_num in all_connections:
                result["in_connections"].append(atom_num)
    
    if result["in_connections"]:
        result["participates"] = True
        result["reason"] = f"原子 {result['in_connections']} 参与了双官能化反应"
    elif result["matched_atoms"]:
        result["reason"] = f"原子在 mapped_smiles 中有标记，但不在 connections 中"
    else:
        result["reason"] = "原子未在 mapped_smiles 中找到标记"
    
    return result


def is_same_compound(smiles1: str, smiles2: str) -> bool:
    """
    判断两个 SMILES 是否表示相同的化合物
    简化处理：直接比较或检查一个是否包含另一个的主要成分
    """
    if not smiles1 or not smiles2:
        return False
    
    # 直接相等
    if smiles1 == smiles2:
        return True
    
    # 分解成组分
    parts1 = set(smiles1.split('.'))
    parts2 = set(smiles2.split('.'))
    
    # 检查是否有交集（部分相同）
    if parts1 & parts2:
        return True
    
    return False


def analyze_and_clean_file(filepath: Path) -> dict:
    """
    分析并清洗单个 JSON 文件
    """
    results = {
        "filename": filepath.name,
        "total_reactions": 0,
        "reactions_analyzed": 0,
        "reactions_with_overlap": 0,  # reagents 与 electrolyte 有重复
        "reactions_cleaned": 0,  # 实际清洗的反应数
        "reagents_removed": 0,  # 删除的 reagent 条目数
        "reagents_kept": 0,  # 保留的重复 reagent 条目数（因为参与了反应）
        "changes": []  # 详细的变更记录
    }
    
    # 读取文件
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if "reactions" not in data:
        return results
    
    results["total_reactions"] = len(data["reactions"])
    
    for reaction in data["reactions"]:
        results["reactions_analyzed"] += 1
        
        # 获取必要字段
        electrolyte = reaction.get("electrochemistry_params", {}).get("electrolyte", "")
        reagents = reaction.get("reagents", {}).get("smiles", [])
        mapped_smiles = reaction.get("mapping_result", {}).get("mapped_smiles", "")
        alkene_info = reaction.get("alkene_info", {})
        connections_c1 = alkene_info.get("connections_c1", [])
        connections_c2 = alkene_info.get("connections_c2", [])
        
        if not electrolyte or not reagents:
            continue
        
        # 检查每个 reagent 是否与 electrolyte 重复
        reagents_to_remove = []
        reagents_to_keep = []
        
        for i, reagent in enumerate(reagents):
            if not reagent:
                continue
                
            if is_same_compound(reagent, electrolyte):
                results["reactions_with_overlap"] += 1
                
                # 检查是否参与反应
                participation = check_reagent_participation(
                    reagent, mapped_smiles, connections_c1, connections_c2
                )
                
                change_record = {
                    "reaction_index": reaction.get("reaction_index", "unknown"),
                    "electrolyte": electrolyte,
                    "reagent": reagent,
                    "mapped_smiles": mapped_smiles,
                    "connections_c1": connections_c1,
                    "connections_c2": connections_c2,
                    "participation_analysis": participation
                }
                
                if participation["participates"]:
                    reagents_to_keep.append((i, reagent, participation))
                    change_record["action"] = "KEPT"
                    change_record["reason"] = participation["reason"]
                    results["reagents_kept"] += 1
                else:
                    reagents_to_remove.append((i, reagent, participation))
                    change_record["action"] = "REMOVED"
                    change_record["reason"] = participation["reason"]
                    results["reagents_removed"] += 1
                
                results["changes"].append(change_record)
        
        # 执行清洗
        if reagents_to_remove:
            results["reactions_cleaned"] += 1
            
            # 记录清洗前的状态
            original_reagents = list(reagents)
            
            # 删除不参与反应的 reagents
            indices_to_remove = [item[0] for item in reagents_to_remove]
            new_reagents = [r for i, r in enumerate(reagents) if i not in indices_to_remove]
            
            # 更新 reaction
            reaction["reagents"]["smiles"] = new_reagents
            reaction["reagents"]["count"] = len(new_reagents)
            
            # 更新变更记录
            for change in results["changes"]:
                if change["reaction_index"] == reaction.get("reaction_index"):
                    change["original_reagents"] = original_reagents
                    change["cleaned_reagents"] = new_reagents
    
    # 保存清洗后的文件
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return results


def generate_detailed_log(results: dict) -> str:
    """生成详细的日志报告"""
    lines = []
    lines.append("=" * 100)
    lines.append("Reagents 参与反应分析与清洗日志")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 100)
    lines.append("")
    
    # 总体摘要
    lines.append("【总体摘要】")
    lines.append("-" * 50)
    lines.append(f"文件名: {results['filename']}")
    lines.append(f"反应总数: {results['total_reactions']}")
    lines.append(f"分析的反应数: {results['reactions_analyzed']}")
    lines.append(f"Reagents 与 Electrolyte 有重叠的反应数: {results['reactions_with_overlap']}")
    lines.append(f"实际清洗的反应数: {results['reactions_cleaned']}")
    lines.append(f"删除的 Reagent 条目数: {results['reagents_removed']}")
    lines.append(f"保留的重复 Reagent 条目数（参与反应）: {results['reagents_kept']}")
    lines.append("")
    
    # 详细变更记录
    lines.append("【详细变更记录】")
    lines.append("=" * 100)
    
    for i, change in enumerate(results["changes"], 1):
        lines.append(f"\n--- 变更 #{i} ---")
        lines.append(f"反应索引: {change['reaction_index']}")
        lines.append(f"操作: {change['action']}")
        lines.append(f"原因: {change['reason']}")
        lines.append("")
        
        lines.append("【Electrolyte】")
        lines.append(f"  {change['electrolyte']}")
        lines.append("")
        
        lines.append("【检查的 Reagent】")
        lines.append(f"  {change['reagent']}")
        lines.append("")
        
        lines.append("【Mapped SMILES】")
        # 格式化 mapped_smiles，方便查看
        mapped = change['mapped_smiles']
        if '>>' in mapped:
            reactants, products = mapped.split('>>')
            lines.append(f"  反应物: {reactants}")
            lines.append(f"  产物: {products}")
        else:
            lines.append(f"  {mapped}")
        lines.append("")
        
        lines.append("【Connections】")
        lines.append(f"  connections_c1: {change['connections_c1']}")
        lines.append(f"  connections_c2: {change['connections_c2']}")
        lines.append("")
        
        lines.append("【参与分析结果】")
        participation = change['participation_analysis']
        lines.append(f"  是否参与反应: {participation['participates']}")
        lines.append(f"  分析原因: {participation['reason']}")
        if participation['matched_atoms']:
            lines.append(f"  匹配到的原子: {participation['matched_atoms']}")
        if participation['in_connections']:
            lines.append(f"  在 connections 中的原子: {participation['in_connections']}")
        lines.append("")
        
        if 'original_reagents' in change:
            lines.append("【清洗前后对比】")
            lines.append(f"  清洗前 Reagents: {change['original_reagents']}")
            lines.append(f"  清洗后 Reagents: {change['cleaned_reagents']}")
            lines.append("")
            
            # 区别分析
            lines.append("【区别分析】")
            removed = set(change['original_reagents']) - set(change['cleaned_reagents'])
            lines.append(f"  删除的物质: {list(removed)}")
            lines.append(f"  删除原因: 该物质与电解质相同，但未参与双官能化反应")
            lines.append(f"            （原子映射未出现在 connections_c1 或 connections_c2 中）")
        
        lines.append("-" * 100)
    
    lines.append("")
    lines.append("=" * 100)
    lines.append("分析完成")
    lines.append("=" * 100)
    
    return "\n".join(lines)


def main():
    # 设置路径
    data_dir = Path(__file__).parent.parent / "data" / "260115_filtered"
    log_dir = Path(__file__).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    # 处理指定的文件
    target_file = data_dir / "alkene_reactions_yield_20to29.json"
    
    print(f"开始分析文件: {target_file.name}")
    
    results = analyze_and_clean_file(target_file)
    
    # 生成详细日志
    log_content = generate_detailed_log(results)
    
    # 保存日志
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filepath = log_dir / f"reagent_participation_analysis_{timestamp}.log"
    
    with open(log_filepath, 'w', encoding='utf-8') as f:
        f.write(log_content)
    
    # 保存 JSON 格式的统计
    json_log_filepath = log_dir / f"reagent_participation_analysis_{timestamp}.json"
    with open(json_log_filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n分析完成！")
    print(f"日志文件保存至: {log_filepath}")
    print(f"JSON 统计保存至: {json_log_filepath}")
    print(f"\n摘要:")
    print(f"  反应总数: {results['total_reactions']}")
    print(f"  有重叠的反应数: {results['reactions_with_overlap']}")
    print(f"  清洗的反应数: {results['reactions_cleaned']}")
    print(f"  删除的 Reagent 条目: {results['reagents_removed']}")
    print(f"  保留的 Reagent 条目: {results['reagents_kept']}")
    
    return log_filepath


if __name__ == "__main__":
    main()
