#!/usr/bin/env python3
"""
分析并清洗 reagents 字段中与 electrolyte 重复但未参与反应的物质 (V2)

改进逻辑：
1. 检查 reagents 中的物质是否与 electrolyte 重复
2. 如果重复，在 mapped_smiles 中找到与该 reagent 对应的 SMILES 片段
3. 检查该片段中的原子是否有标记，且标记出现在 connections_c1 或 connections_c2 中
4. 关键改进：确保原子标记真正来自该 reagent 的 SMILES 片段，而非其他底物
"""

import json
import re
import os
from datetime import datetime
from pathlib import Path
from copy import deepcopy


def remove_atom_mapping(smiles: str) -> str:
    """
    移除 SMILES 中的原子映射编号
    例如: [CH3:1] -> [CH3], [S:8] -> [S]
    """
    if not smiles:
        return ""
    # 移除 :数字 部分
    result = re.sub(r':(\d+)', '', smiles)
    return result


def normalize_smiles(smiles: str) -> str:
    """
    标准化 SMILES 用于比较
    移除原子映射，排序组分
    """
    if not smiles:
        return ""
    # 移除原子映射
    no_mapping = remove_atom_mapping(smiles)
    # 分割并排序组分
    parts = sorted(no_mapping.split('.'))
    return '.'.join(parts)


def extract_atom_mappings_from_fragment(fragment: str) -> dict:
    """
    从 SMILES 片段中提取原子映射信息
    返回: {原子映射编号: 原子符号}
    """
    if not fragment:
        return {}
    
    # 匹配 [原子:编号] 模式
    pattern = r'\[([^\]]+):(\d+)\]'
    matches = re.findall(pattern, fragment)
    
    atom_mappings = {}
    for atom, num in matches:
        atom_mappings[int(num)] = atom
    
    return atom_mappings


def find_matching_fragment_in_mapped_smiles(reagent_smiles: str, mapped_smiles: str) -> tuple:
    """
    在 mapped_smiles 中找到与 reagent 对应的片段
    
    返回: (matched_fragment, atom_mappings_in_fragment)
    """
    if not reagent_smiles or not mapped_smiles:
        return None, {}
    
    # 标准化 reagent
    reagent_normalized = normalize_smiles(reagent_smiles)
    reagent_parts = set(reagent_normalized.split('.'))
    
    # 分割 mapped_smiles（先分离反应物和产物）
    if '>>' in mapped_smiles:
        reactants_part = mapped_smiles.split('>>')[0]
    else:
        reactants_part = mapped_smiles
    
    # 分割成各个组分
    fragments = reactants_part.split('.')
    
    # 找到与 reagent 匹配的片段
    matched_fragments = []
    for fragment in fragments:
        fragment_normalized = normalize_smiles(fragment)
        # 检查是否匹配（单个组分或多组分）
        if fragment_normalized in reagent_parts:
            matched_fragments.append(fragment)
        # 也检查多组分 reagent 的情况
        fragment_parts = set(fragment_normalized.split('.'))
        if fragment_parts & reagent_parts:  # 有交集
            matched_fragments.append(fragment)
    
    # 提取匹配片段中的原子映射
    atom_mappings = {}
    for frag in matched_fragments:
        mappings = extract_atom_mappings_from_fragment(frag)
        atom_mappings.update(mappings)
    
    return matched_fragments, atom_mappings


def check_reagent_participation_v2(reagent_smiles: str, mapped_smiles: str, 
                                   connections_c1: list, connections_c2: list) -> dict:
    """
    检查 reagent 是否参与了反应 (V2 - 改进版)
    
    关键改进：确保原子标记真正来自该 reagent 的 SMILES 片段
    """
    result = {
        "participates": False,
        "reason": "",
        "matched_fragments": [],
        "atom_mappings_in_reagent": {},
        "atoms_in_connections": []
    }
    
    if not reagent_smiles or not mapped_smiles:
        result["reason"] = "缺少必要的 SMILES 信息"
        return result
    
    # 在 mapped_smiles 中找到与 reagent 对应的片段
    matched_fragments, atom_mappings = find_matching_fragment_in_mapped_smiles(
        reagent_smiles, mapped_smiles
    )
    
    result["matched_fragments"] = matched_fragments
    result["atom_mappings_in_reagent"] = atom_mappings
    
    if not matched_fragments:
        result["reason"] = "在 mapped_smiles 中未找到与 reagent 匹配的片段"
        return result
    
    if not atom_mappings:
        result["reason"] = "reagent 对应的片段中没有原子被标记（原子映射）"
        return result
    
    # 合并 connections
    all_connections = set(connections_c1 or []) | set(connections_c2 or [])
    
    # 检查 reagent 片段中的原子映射是否出现在 connections 中
    for atom_num in atom_mappings.keys():
        if atom_num in all_connections:
            result["atoms_in_connections"].append(atom_num)
    
    if result["atoms_in_connections"]:
        result["participates"] = True
        result["reason"] = f"reagent 中的原子 {result['atoms_in_connections']} 参与了双官能化反应"
    else:
        result["reason"] = f"reagent 片段中有原子映射 {list(atom_mappings.keys())}，但不在 connections {list(all_connections)} 中"
    
    return result


def is_same_compound(smiles1: str, smiles2: str) -> bool:
    """
    判断两个 SMILES 是否表示相同的化合物
    """
    if not smiles1 or not smiles2:
        return False
    
    # 标准化后比较
    norm1 = normalize_smiles(smiles1)
    norm2 = normalize_smiles(smiles2)
    
    if norm1 == norm2:
        return True
    
    # 检查组分是否有交集
    parts1 = set(norm1.split('.'))
    parts2 = set(norm2.split('.'))
    
    # 如果主要组分相同，视为相同化合物
    if parts1 == parts2:
        return True
    
    # 检查是否有显著交集（超过一半的组分相同）
    intersection = parts1 & parts2
    if len(intersection) > 0 and len(intersection) >= min(len(parts1), len(parts2)) / 2:
        return True
    
    return False


def analyze_and_clean_file_v2(input_filepath: Path, output_filepath: Path) -> dict:
    """
    分析并清洗单个 JSON 文件 (V2 版本)
    """
    results = {
        "filename": input_filepath.name,
        "output_filename": output_filepath.name,
        "total_reactions": 0,
        "reactions_analyzed": 0,
        "reactions_with_overlap": 0,
        "reactions_cleaned": 0,
        "reagents_removed": 0,
        "reagents_kept": 0,
        "changes": []
    }
    
    # 读取文件
    with open(input_filepath, 'r', encoding='utf-8') as f:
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
        has_overlap = False
        
        for i, reagent in enumerate(reagents):
            if not reagent:
                continue
                
            if is_same_compound(reagent, electrolyte):
                has_overlap = True
                
                # 检查是否参与反应 (V2)
                participation = check_reagent_participation_v2(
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
                    change_record["action"] = "KEPT"
                    change_record["reason"] = participation["reason"]
                    results["reagents_kept"] += 1
                else:
                    reagents_to_remove.append((i, reagent, participation))
                    change_record["action"] = "REMOVED"
                    change_record["reason"] = participation["reason"]
                    results["reagents_removed"] += 1
                
                results["changes"].append(change_record)
        
        if has_overlap:
            results["reactions_with_overlap"] += 1
        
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
                if change["reaction_index"] == reaction.get("reaction_index") and "original_reagents" not in change:
                    change["original_reagents"] = original_reagents
                    change["cleaned_reagents"] = new_reagents
    
    # 确保输出目录存在
    output_filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存清洗后的文件到新位置
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return results


def generate_detailed_log_v2(results: dict) -> str:
    """生成详细的日志报告 (V2)"""
    lines = []
    lines.append("=" * 100)
    lines.append("Reagents 参与反应分析与清洗日志 (V2 - 改进版)")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 100)
    lines.append("")
    
    lines.append("【改进说明】")
    lines.append("-" * 50)
    lines.append("V2 版本改进：确保原子标记真正来自该 reagent 的 SMILES 片段，而非其他底物")
    lines.append("例如：[O-]S(=O)S(=O)(=O)[O-].[Na+].[Na+] 与 C[S:8](=[O:9])(=[O:10])O 是不同的物质")
    lines.append("      即使都含有 S 原子，也需要分别判断")
    lines.append("")
    
    # 总体摘要
    lines.append("【总体摘要】")
    lines.append("-" * 50)
    lines.append(f"输入文件: {results['filename']}")
    lines.append(f"输出文件: {results['output_filename']}")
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
        
        lines.append("【V2 参与分析结果】")
        participation = change['participation_analysis']
        lines.append(f"  是否参与反应: {participation['participates']}")
        lines.append(f"  分析原因: {participation['reason']}")
        if participation.get('matched_fragments'):
            lines.append(f"  在 mapped_smiles 中匹配到的片段: {participation['matched_fragments']}")
        if participation.get('atom_mappings_in_reagent'):
            lines.append(f"  reagent 片段中的原子映射: {participation['atom_mappings_in_reagent']}")
        if participation.get('atoms_in_connections'):
            lines.append(f"  出现在 connections 中的原子: {participation['atoms_in_connections']}")
        lines.append("")
        
        if 'original_reagents' in change:
            lines.append("【清洗前后对比】")
            lines.append(f"  清洗前 Reagents: {change['original_reagents']}")
            lines.append(f"  清洗后 Reagents: {change['cleaned_reagents']}")
            lines.append("")
            
            removed = set(change['original_reagents']) - set(change['cleaned_reagents'])
            lines.append("【区别分析】")
            lines.append(f"  删除的物质: {list(removed)}")
            lines.append(f"  删除原因: 该物质与电解质相同，且其原子未参与双官能化反应")
        
        lines.append("-" * 100)
    
    lines.append("")
    lines.append("=" * 100)
    lines.append("分析完成")
    lines.append("=" * 100)
    
    return "\n".join(lines)


def main():
    # 设置路径
    base_dir = Path(__file__).parent.parent
    input_dir = base_dir / "data" / "260115_filtered"
    output_dir = base_dir / "data" / "260115_filtered_2"
    log_dir = base_dir / "logs"
    
    # 确保目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    
    # 处理指定的文件
    input_file = input_dir / "alkene_reactions_yield_20to29.json"
    output_file = output_dir / "alkene_reactions_yield_20to29.json"
    
    print(f"开始分析文件: {input_file.name}")
    print(f"输出文件将保存到: {output_file}")
    
    results = analyze_and_clean_file_v2(input_file, output_file)
    
    # 生成详细日志
    log_content = generate_detailed_log_v2(results)
    
    # 保存日志
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filepath = log_dir / f"reagent_participation_analysis_v2_{timestamp}.log"
    
    with open(log_filepath, 'w', encoding='utf-8') as f:
        f.write(log_content)
    
    # 保存 JSON 格式的统计
    json_log_filepath = log_dir / f"reagent_participation_analysis_v2_{timestamp}.json"
    with open(json_log_filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n分析完成！")
    print(f"清洗后的数据保存至: {output_file}")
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
