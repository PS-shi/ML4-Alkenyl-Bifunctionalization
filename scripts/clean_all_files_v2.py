#!/usr/bin/env python3
"""
批量清洗 260115_filtered 目录下的所有 JSON 文件
使用 V2 版本的 reagent 参与分析逻辑

输出：
- 清洗后的数据文件放在 260115_filtered_2 目录
- 每个文件对应的 log 文件也放在 260115_filtered_2 目录
"""

import json
import re
import os
from datetime import datetime
from pathlib import Path
from copy import deepcopy


def remove_atom_mapping(smiles: str) -> str:
    """移除 SMILES 中的原子映射编号"""
    if not smiles:
        return ""
    result = re.sub(r':(\d+)', '', smiles)
    return result


def normalize_smiles(smiles: str) -> str:
    """标准化 SMILES 用于比较"""
    if not smiles:
        return ""
    no_mapping = remove_atom_mapping(smiles)
    parts = sorted(no_mapping.split('.'))
    return '.'.join(parts)


def extract_atom_mappings_from_fragment(fragment: str) -> dict:
    """从 SMILES 片段中提取原子映射信息"""
    if not fragment:
        return {}
    
    pattern = r'\[([^\]]+):(\d+)\]'
    matches = re.findall(pattern, fragment)
    
    atom_mappings = {}
    for atom, num in matches:
        atom_mappings[int(num)] = atom
    
    return atom_mappings


def find_matching_fragment_in_mapped_smiles(reagent_smiles: str, mapped_smiles: str) -> tuple:
    """在 mapped_smiles 中找到与 reagent 对应的片段"""
    if not reagent_smiles or not mapped_smiles:
        return None, {}
    
    reagent_normalized = normalize_smiles(reagent_smiles)
    reagent_parts = set(reagent_normalized.split('.'))
    
    if '>>' in mapped_smiles:
        reactants_part = mapped_smiles.split('>>')[0]
    else:
        reactants_part = mapped_smiles
    
    fragments = reactants_part.split('.')
    
    matched_fragments = []
    for fragment in fragments:
        fragment_normalized = normalize_smiles(fragment)
        if fragment_normalized in reagent_parts:
            matched_fragments.append(fragment)
        fragment_parts = set(fragment_normalized.split('.'))
        if fragment_parts & reagent_parts:
            matched_fragments.append(fragment)
    
    atom_mappings = {}
    for frag in matched_fragments:
        mappings = extract_atom_mappings_from_fragment(frag)
        atom_mappings.update(mappings)
    
    return matched_fragments, atom_mappings


def check_reagent_participation_v2(reagent_smiles: str, mapped_smiles: str, 
                                   connections_c1: list, connections_c2: list) -> dict:
    """检查 reagent 是否参与了反应 (V2)"""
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
    
    all_connections = set(connections_c1 or []) | set(connections_c2 or [])
    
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
    """判断两个 SMILES 是否表示相同的化合物"""
    if not smiles1 or not smiles2:
        return False
    
    norm1 = normalize_smiles(smiles1)
    norm2 = normalize_smiles(smiles2)
    
    if norm1 == norm2:
        return True
    
    parts1 = set(norm1.split('.'))
    parts2 = set(norm2.split('.'))
    
    if parts1 == parts2:
        return True
    
    intersection = parts1 & parts2
    if len(intersection) > 0 and len(intersection) >= min(len(parts1), len(parts2)) / 2:
        return True
    
    return False


def analyze_and_clean_file_v2(input_filepath: Path, output_filepath: Path) -> dict:
    """分析并清洗单个 JSON 文件"""
    results = {
        "input_filepath": str(input_filepath),
        "output_filepath": str(output_filepath),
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
    
    with open(input_filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if "reactions" not in data:
        return results
    
    results["total_reactions"] = len(data["reactions"])
    
    for reaction in data["reactions"]:
        results["reactions_analyzed"] += 1
        
        electrolyte = reaction.get("electrochemistry_params", {}).get("electrolyte", "")
        reagents = reaction.get("reagents", {}).get("smiles", [])
        mapped_smiles = reaction.get("mapping_result", {}).get("mapped_smiles", "")
        alkene_info = reaction.get("alkene_info", {})
        connections_c1 = alkene_info.get("connections_c1", [])
        connections_c2 = alkene_info.get("connections_c2", [])
        
        if not electrolyte or not reagents:
            continue
        
        reagents_to_remove = []
        has_overlap = False
        
        for i, reagent in enumerate(reagents):
            if not reagent:
                continue
                
            if is_same_compound(reagent, electrolyte):
                has_overlap = True
                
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
        
        if reagents_to_remove:
            results["reactions_cleaned"] += 1
            original_reagents = list(reagents)
            indices_to_remove = [item[0] for item in reagents_to_remove]
            new_reagents = [r for i, r in enumerate(reagents) if i not in indices_to_remove]
            
            reaction["reagents"]["smiles"] = new_reagents
            reaction["reagents"]["count"] = len(new_reagents)
            
            for change in results["changes"]:
                if change["reaction_index"] == reaction.get("reaction_index") and "original_reagents" not in change:
                    change["original_reagents"] = original_reagents
                    change["cleaned_reagents"] = new_reagents
    
    output_filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return results


def generate_detailed_log_v2(results: dict) -> str:
    """生成详细的日志报告"""
    lines = []
    lines.append("=" * 100)
    lines.append("Reagents 参与反应分析与清洗日志 (V2 - 改进版)")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 100)
    lines.append("")
    
    lines.append("【改进说明】")
    lines.append("-" * 50)
    lines.append("V2 版本改进：确保原子标记真正来自该 reagent 的 SMILES 片段，而非其他底物")
    lines.append("")
    
    lines.append("【总体摘要】")
    lines.append("-" * 50)
    lines.append(f"输入文件路径: {results['input_filepath']}")
    lines.append(f"输出文件路径: {results['output_filepath']}")
    lines.append(f"反应总数: {results['total_reactions']}")
    lines.append(f"分析的反应数: {results['reactions_analyzed']}")
    lines.append(f"Reagents 与 Electrolyte 有重叠的反应数: {results['reactions_with_overlap']}")
    lines.append(f"实际清洗的反应数: {results['reactions_cleaned']}")
    lines.append(f"删除的 Reagent 条目数: {results['reagents_removed']}")
    lines.append(f"保留的重复 Reagent 条目数（参与反应）: {results['reagents_kept']}")
    lines.append("")
    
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
    base_dir = Path(__file__).parent.parent
    input_dir = base_dir / "data" / "260115_filtered"
    output_dir = base_dir / "data" / "260115_filtered_2"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有需要处理的 JSON 文件（排除 _summary.json）
    json_files = sorted([f for f in input_dir.glob("*.json") if f.name != "_summary.json"])
    
    print(f"找到 {len(json_files)} 个文件待处理")
    print(f"输出目录: {output_dir}")
    print("=" * 60)
    
    all_results = []
    total_summary = {
        "total_files": len(json_files),
        "total_reactions": 0,
        "total_reactions_with_overlap": 0,
        "total_reactions_cleaned": 0,
        "total_reagents_removed": 0,
        "total_reagents_kept": 0
    }
    
    for filepath in json_files:
        print(f"\n处理文件: {filepath.name}")
        
        output_file = output_dir / filepath.name
        results = analyze_and_clean_file_v2(filepath, output_file)
        
        # 生成并保存 log 文件
        log_content = generate_detailed_log_v2(results)
        log_filename = filepath.stem + "_cleaning_log.txt"
        log_filepath = output_dir / log_filename
        
        with open(log_filepath, 'w', encoding='utf-8') as f:
            f.write(log_content)
        
        # 更新总计
        total_summary["total_reactions"] += results["total_reactions"]
        total_summary["total_reactions_with_overlap"] += results["reactions_with_overlap"]
        total_summary["total_reactions_cleaned"] += results["reactions_cleaned"]
        total_summary["total_reagents_removed"] += results["reagents_removed"]
        total_summary["total_reagents_kept"] += results["reagents_kept"]
        
        all_results.append({
            "filename": filepath.name,
            "total_reactions": results["total_reactions"],
            "reactions_with_overlap": results["reactions_with_overlap"],
            "reactions_cleaned": results["reactions_cleaned"],
            "reagents_removed": results["reagents_removed"],
            "reagents_kept": results["reagents_kept"],
            "log_file": log_filename
        })
        
        print(f"  反应总数: {results['total_reactions']}")
        print(f"  有重叠的反应: {results['reactions_with_overlap']}")
        print(f"  清洗的反应: {results['reactions_cleaned']}")
        print(f"  删除的 Reagent: {results['reagents_removed']}")
        print(f"  保留的 Reagent: {results['reagents_kept']}")
        print(f"  日志文件: {log_filepath}")
    
    # 生成总体摘要文件
    summary_content = {
        "description": "Reagent 参与反应分析与清洗总结 (V2)",
        "generation_time": datetime.now().isoformat(),
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "total_summary": total_summary,
        "file_details": all_results
    }
    
    summary_filepath = output_dir / "_cleaning_summary.json"
    with open(summary_filepath, 'w', encoding='utf-8') as f:
        json.dump(summary_content, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 60)
    print("全部处理完成！")
    print("=" * 60)
    print(f"\n【总体摘要】")
    print(f"  处理文件数: {total_summary['total_files']}")
    print(f"  反应总数: {total_summary['total_reactions']}")
    print(f"  有重叠的反应数: {total_summary['total_reactions_with_overlap']}")
    print(f"  清洗的反应数: {total_summary['total_reactions_cleaned']}")
    print(f"  删除的 Reagent 总数: {total_summary['total_reagents_removed']}")
    print(f"  保留的 Reagent 总数: {total_summary['total_reagents_kept']}")
    print(f"\n总结文件: {summary_filepath}")


if __name__ == "__main__":
    main()
