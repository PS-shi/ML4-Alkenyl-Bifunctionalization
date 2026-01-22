#!/usr/bin/env python3
"""
清洗 260115_filtered 目录下的 JSON 文件
删除 catalysts 和 reagents 字段中的电解质（季铵盐、锂盐等）
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path


# 电解质 SMILES 模式列表
ELECTROLYTE_PATTERNS = [
    # 四丁基铵盐 (TBA) - 各种阴离子
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.\[Cl-\]',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.\[I-\]',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.\[Br-\]',
    r'\[B-\]\(F\)\(F\)\(F\)F\.CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.F\[P-\]\(F\)\(F\)\(F\)\(F\)F',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.\[O-\]Cl\(=O\)\(=O\)=O',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.CC\(\[O-\]\)=O',
    r'CCCC\[N\+\]\(CCCC\)\(CCCC\)CCCC\.\[B-\]\(F\)\(F\)\(F\)F',
    
    # 四乙基铵盐 (TEA) - 各种阴离子
    r'CC\[N\+\]\(CC\)\(CC\)CC\.\[Cl-\]',
    r'CC\[N\+\]\(CC\)\(CC\)CC\.\[I-\]',
    r'CC\[N\+\]\(CC\)\(CC\)CC\.\[Br-\]',
    r'\[B-\]\(F\)\(F\)\(F\)F\.CC\[N\+\]\(CC\)\(CC\)CC',
    r'CC\[N\+\]\(CC\)\(CC\)CC\.F\[P-\]\(F\)\(F\)\(F\)\(F\)F',
    r'CC\[N\+\]\(CC\)\(CC\)CC\.\[O-\]Cl\(=O\)\(=O\)=O',
    r'CC\[N\+\]\(CC\)\(CC\)CC\.\[B-\]\(F\)\(F\)\(F\)F',
    
    # 锂盐
    r'\[Li\+\]\.O\.O\.O\.\[O-\]\[Cl\]\(=O\)\(=O\)=O',  # LiClO4·3H2O
    r'\[Li\+\]\.\[O-\]\[Cl\]\(=O\)\(=O\)=O',  # LiClO4
    r'\[Li\+\]\.\[O-\]Cl\(=O\)\(=O\)=O',  # LiClO4 另一种写法
    r'\[Li\+\]\.\[B-\]\(F\)\(F\)\(F\)F',  # LiBF4
    r'\[Li\+\]\.F\[P-\]\(F\)\(F\)\(F\)\(F\)F',  # LiPF6
    r'\[Li\+\]\.\[ClO4-\]',  # LiClO4 简写
    
    # 钠盐（纯电解质）
    r'\[Na\+\]\.\[Cl-\]',  # NaCl
    
    # 钾盐（纯电解质）
    r'\[K\+\]\.\[Cl-\]',  # KCl
]

# 精确匹配的电解质 SMILES
EXACT_ELECTROLYTES = {
    # 季铵盐
    "CCCC[N+](CCCC)(CCCC)CCCC.[Cl-]",
    "CCCC[N+](CCCC)(CCCC)CCCC.[I-]",
    "CCCC[N+](CCCC)(CCCC)CCCC.[Br-]",
    "[B-](F)(F)(F)F.CCCC[N+](CCCC)(CCCC)CCCC",
    "CCCC[N+](CCCC)(CCCC)CCCC.F[P-](F)(F)(F)(F)F",
    "CCCC[N+](CCCC)(CCCC)CCCC.[O-]Cl(=O)(=O)=O",
    "CCCC[N+](CCCC)(CCCC)CCCC.CC([O-])=O",
    "CCCC[N+](CCCC)(CCCC)CCCC.[B-](F)(F)(F)F",
    
    "CC[N+](CC)(CC)CC.[Cl-]",
    "CC[N+](CC)(CC)CC.[I-]",
    "CC[N+](CC)(CC)CC.[Br-]",
    "[B-](F)(F)(F)F.CC[N+](CC)(CC)CC",
    "CC[N+](CC)(CC)CC.F[P-](F)(F)(F)(F)F",
    "CC[N+](CC)(CC)CC.[O-]Cl(=O)(=O)=O",
    "CC[N+](CC)(CC)CC.[B-](F)(F)(F)F",
    
    # 锂盐
    "[Li+].O.O.O.[O-][Cl](=O)(=O)=O",
    "[Li+].[O-][Cl](=O)(=O)=O",
    "[Li+].[O-]Cl(=O)(=O)=O",
    "[Li+].[B-](F)(F)(F)F",
    "[Li+].F[P-](F)(F)(F)(F)F",
    "[Li+].[ClO4-]",
    
    # 钠盐
    "[Na+].[Cl-]",
    
    # 钾盐
    "[K+].[Cl-]",
}


def is_electrolyte(smiles: str) -> bool:
    """判断 SMILES 是否为电解质"""
    # 处理空值
    if smiles is None:
        return False
    
    # 精确匹配
    if smiles in EXACT_ELECTROLYTES:
        return True
    
    # 模式匹配 - 含有季铵阳离子结构
    # 四丁基铵
    if "CCCC[N+](CCCC)(CCCC)CCCC" in smiles:
        # 检查是否与阴离子配对（电解质特征）
        if any(anion in smiles for anion in ['[Cl-]', '[I-]', '[Br-]', '[B-](F)(F)(F)F', 
                                               'F[P-](F)(F)(F)(F)F', '[O-]Cl(=O)(=O)=O',
                                               'CC([O-])=O', '[O-][Cl](=O)(=O)=O']):
            return True
    
    # 四乙基铵
    if "CC[N+](CC)(CC)CC" in smiles:
        if any(anion in smiles for anion in ['[Cl-]', '[I-]', '[Br-]', '[B-](F)(F)(F)F', 
                                               'F[P-](F)(F)(F)(F)F', '[O-]Cl(=O)(=O)=O',
                                               '[O-][Cl](=O)(=O)=O']):
            return True
    
    # 锂盐
    if "[Li+]" in smiles:
        if any(anion in smiles for anion in ['[O-][Cl](=O)(=O)=O', '[O-]Cl(=O)(=O)=O',
                                               '[B-](F)(F)(F)F', 'F[P-](F)(F)(F)(F)F',
                                               '[ClO4-]']):
            return True
    
    return False


def clean_reaction(reaction: dict) -> tuple:
    """
    清洗单个反应的 catalysts 和 reagents 字段
    返回 (cleaned_reaction, removed_items)
    """
    removed_items = {
        "catalysts": [],
        "reagents": []
    }
    
    # 清洗催化剂
    if "catalysts" in reaction and reaction["catalysts"] and "smiles" in reaction["catalysts"]:
        original_catalysts = reaction["catalysts"]["smiles"]
        if original_catalysts:
            cleaned_catalysts = []
            for smiles in original_catalysts:
                if smiles is None:
                    continue
                if is_electrolyte(smiles):
                    removed_items["catalysts"].append(smiles)
                else:
                    cleaned_catalysts.append(smiles)
            reaction["catalysts"]["smiles"] = cleaned_catalysts
            reaction["catalysts"]["count"] = len(cleaned_catalysts)
    
    # 清洗试剂
    if "reagents" in reaction and reaction["reagents"] and "smiles" in reaction["reagents"]:
        original_reagents = reaction["reagents"]["smiles"]
        if original_reagents:
            cleaned_reagents = []
            for smiles in original_reagents:
                if smiles is None:
                    continue
                if is_electrolyte(smiles):
                    removed_items["reagents"].append(smiles)
                else:
                    cleaned_reagents.append(smiles)
            reaction["reagents"]["smiles"] = cleaned_reagents
            reaction["reagents"]["count"] = len(cleaned_reagents)
    
    return reaction, removed_items


def process_file(filepath: Path) -> dict:
    """处理单个 JSON 文件，返回统计信息"""
    stats = {
        "filename": filepath.name,
        "total_reactions": 0,
        "reactions_with_removed_electrolytes": 0,
        "total_catalysts_removed": 0,
        "total_reagents_removed": 0,
        "removed_electrolytes": {
            "catalysts": {},
            "reagents": {}
        }
    }
    
    # 读取 JSON 文件
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if "reactions" not in data:
        return stats
    
    stats["total_reactions"] = len(data["reactions"])
    
    # 处理每个反应
    for reaction in data["reactions"]:
        cleaned_reaction, removed_items = clean_reaction(reaction)
        
        has_removed = False
        
        # 统计删除的催化剂
        for smiles in removed_items["catalysts"]:
            stats["total_catalysts_removed"] += 1
            stats["removed_electrolytes"]["catalysts"][smiles] = \
                stats["removed_electrolytes"]["catalysts"].get(smiles, 0) + 1
            has_removed = True
        
        # 统计删除的试剂
        for smiles in removed_items["reagents"]:
            stats["total_reagents_removed"] += 1
            stats["removed_electrolytes"]["reagents"][smiles] = \
                stats["removed_electrolytes"]["reagents"].get(smiles, 0) + 1
            has_removed = True
        
        if has_removed:
            stats["reactions_with_removed_electrolytes"] += 1
    
    # 保存清洗后的文件
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return stats


def main():
    # 设置路径
    data_dir = Path(__file__).parent.parent / "data" / "260115_filtered"
    log_dir = Path(__file__).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    # 收集所有统计信息
    all_stats = []
    total_summary = {
        "total_files_processed": 0,
        "total_reactions_processed": 0,
        "total_reactions_affected": 0,
        "total_catalysts_removed": 0,
        "total_reagents_removed": 0,
        "all_removed_electrolytes": {
            "catalysts": {},
            "reagents": {}
        }
    }
    
    # 处理所有 JSON 文件（排除 _summary.json）
    json_files = sorted([f for f in data_dir.glob("*.json") if f.name != "_summary.json"])
    
    print(f"开始处理 {len(json_files)} 个文件...")
    
    for filepath in json_files:
        print(f"  处理: {filepath.name}")
        stats = process_file(filepath)
        all_stats.append(stats)
        
        # 更新总体统计
        total_summary["total_files_processed"] += 1
        total_summary["total_reactions_processed"] += stats["total_reactions"]
        total_summary["total_reactions_affected"] += stats["reactions_with_removed_electrolytes"]
        total_summary["total_catalysts_removed"] += stats["total_catalysts_removed"]
        total_summary["total_reagents_removed"] += stats["total_reagents_removed"]
        
        # 合并电解质统计
        for field in ["catalysts", "reagents"]:
            for smiles, count in stats["removed_electrolytes"][field].items():
                total_summary["all_removed_electrolytes"][field][smiles] = \
                    total_summary["all_removed_electrolytes"][field].get(smiles, 0) + count
    
    # 生成日志报告
    log_content = generate_log_report(all_stats, total_summary)
    
    # 保存日志文件
    log_filepath = log_dir / f"electrolyte_cleaning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with open(log_filepath, 'w', encoding='utf-8') as f:
        f.write(log_content)
    
    # 同时保存 JSON 格式的详细统计
    json_log_filepath = log_dir / f"electrolyte_cleaning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "summary": total_summary,
        "file_details": all_stats
    }
    with open(json_log_filepath, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n清洗完成！")
    print(f"日志文件保存至: {log_filepath}")
    print(f"JSON 统计保存至: {json_log_filepath}")
    
    return log_filepath


def generate_log_report(all_stats: list, total_summary: dict) -> str:
    """生成日志报告"""
    lines = []
    lines.append("=" * 80)
    lines.append("电解质清洗日志报告")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    
    # 总体摘要
    lines.append("【总体摘要】")
    lines.append("-" * 40)
    lines.append(f"处理文件数量: {total_summary['total_files_processed']}")
    lines.append(f"处理反应总数: {total_summary['total_reactions_processed']}")
    lines.append(f"受影响反应数: {total_summary['total_reactions_affected']}")
    lines.append(f"删除催化剂条目数: {total_summary['total_catalysts_removed']}")
    lines.append(f"删除试剂条目数: {total_summary['total_reagents_removed']}")
    lines.append(f"总删除条目数: {total_summary['total_catalysts_removed'] + total_summary['total_reagents_removed']}")
    lines.append("")
    
    # 删除的电解质类型统计
    lines.append("【删除的电解质类型 - 催化剂字段】")
    lines.append("-" * 40)
    if total_summary["all_removed_electrolytes"]["catalysts"]:
        sorted_catalysts = sorted(
            total_summary["all_removed_electrolytes"]["catalysts"].items(),
            key=lambda x: x[1], reverse=True
        )
        for smiles, count in sorted_catalysts:
            lines.append(f"  {smiles}")
            lines.append(f"    数量: {count}")
    else:
        lines.append("  无")
    lines.append("")
    
    lines.append("【删除的电解质类型 - 试剂字段】")
    lines.append("-" * 40)
    if total_summary["all_removed_electrolytes"]["reagents"]:
        sorted_reagents = sorted(
            total_summary["all_removed_electrolytes"]["reagents"].items(),
            key=lambda x: x[1], reverse=True
        )
        for smiles, count in sorted_reagents:
            lines.append(f"  {smiles}")
            lines.append(f"    数量: {count}")
    else:
        lines.append("  无")
    lines.append("")
    
    # 各文件详细统计
    lines.append("【各文件详细统计】")
    lines.append("-" * 40)
    for stats in all_stats:
        lines.append(f"\n文件: {stats['filename']}")
        lines.append(f"  反应总数: {stats['total_reactions']}")
        lines.append(f"  受影响反应数: {stats['reactions_with_removed_electrolytes']}")
        lines.append(f"  删除催化剂: {stats['total_catalysts_removed']}")
        lines.append(f"  删除试剂: {stats['total_reagents_removed']}")
    
    lines.append("")
    lines.append("=" * 80)
    lines.append("清洗完成")
    lines.append("=" * 80)
    
    return "\n".join(lines)


if __name__ == "__main__":
    main()
