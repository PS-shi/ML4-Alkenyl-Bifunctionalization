#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
烯烃反应机理可视化与中文翻译报告生成器
Alkene Reaction Mechanism Visualization and Chinese Translation Report Generator

该脚本读取分析后的反应数据，生成包含反应机理可视化和中文翻译的Markdown报告。
"""

import json
import os
from typing import Dict, List, Any, Optional

# ================= 机理类型中英文对照 =================
MECHANISM_TYPE_TRANSLATIONS = {
    "coordination / oxidation": "配位/氧化",
    "coordination / anodic oxidation": "配位/阳极氧化",
    "anodic oxidation / coordination": "阳极氧化/配位",
    "anodic oxidation": "阳极氧化",
    "anodic oxidation / radical formation": "阳极氧化/自由基形成",
    "C-H activation (CMD)": "C-H活化 (协同金属化脱质子 CMD)",
    "C-H activation": "C-H活化",
    "migratory insertion": "迁移插入",
    "reductive elimination": "还原消除",
    "oxidative induced reductive elimination": "氧化诱导还原消除",
    "radical addition": "自由基加成",
    "single electron transfer (oxidation)": "单电子转移 (氧化)",
    "single electron transfer (reduction)": "单电子转移 (还原)",
    "single electron transfer": "单电子转移",
    "nucleophilic attack": "亲核进攻",
    "electrophilic attack": "亲电进攻",
    "proton transfer": "质子转移",
    "ligand exchange": "配体交换",
    "oxidative addition": "氧化加成",
    "transmetalation": "转金属化",
    "beta-hydride elimination": "β-氢消除",
    "radical coupling": "自由基偶联",
    "radical-polar crossover": "自由基-极性交叉",
    "homolytic cleavage": "均裂",
    "heterolytic cleavage": "异裂",
    "cyclization": "环化",
    "ring closure": "闭环",
    "coordination": "配位",
}

# ================= 电化学术语中英文对照 =================
ELECTROCHEMISTRY_TRANSLATIONS = {
    "anode": "阳极",
    "cathode": "阴极",
    "electrode_effect": "电极效应",
    "electrolyte_effect": "电解质效应",
    "solvent_effect": "溶剂效应",
    "potential_effect": "电位效应",
    "other_factors": "其他因素",
    "CCE": "恒电流电解 (CCE)",
    "CPE": "恒电位电解 (CPE)",
    "undivided": "无隔膜电解槽",
    "divided": "有隔膜电解槽",
    "reticulated vitreous carbon": "网状玻碳 (RVC)",
    "platinum": "铂",
    "graphite felt": "石墨毡",
    "nickel plate": "镍板",
    "carbon rod": "碳棒",
    "graphite rod": "石墨棒",
}


def translate_mechanism_type(mech_type: str) -> str:
    """翻译机理类型"""
    return MECHANISM_TYPE_TRANSLATIONS.get(mech_type, mech_type)


def translate_electrochemistry_term(term: str) -> str:
    """翻译电化学术语"""
    return ELECTROCHEMISTRY_TRANSLATIONS.get(term, term)


def format_smiles_for_display(smiles: str, max_len: int = 80) -> str:
    """格式化SMILES以便显示"""
    if len(smiles) <= max_len:
        return smiles
    return smiles[:max_len] + "..."


def generate_reaction_header(reaction: Dict, idx: int) -> str:
    """生成反应标题部分"""
    orig = reaction.get("original_reaction", {})
    rxn_idx = str(reaction.get("reaction_index", f"未知_{idx}"))
    scheme_info = orig.get("scheme_info", "")
    
    lines = [
        f"---",
        f"",
        f"## 反应 {idx + 1}: {rxn_idx}",
        f"",
    ]
    
    if scheme_info:
        lines.append(f"**方案信息**: {scheme_info}")
        lines.append("")
    
    return "\n".join(lines)


def generate_reaction_info(reaction: Dict) -> str:
    """生成反应基本信息"""
    orig = reaction.get("original_reaction", {})
    
    # 反应物信息
    reactants = orig.get("reactants", {})
    reactant_names = reactants.get("names", [])
    reactant_smiles = reactants.get("smiles", [])
    
    # 产物信息
    products = orig.get("products", {})
    product_names = products.get("names", [])
    product_smiles = products.get("smiles", [])
    product_yield = products.get("yield", "N/A")
    
    # 反应SMILES
    rxn_smiles = orig.get("reaction_smiles", "")
    
    lines = [
        "### 📋 反应概览",
        "",
        "#### 反应方程式",
        "",
        "```",
        rxn_smiles,
        "```",
        "",
        f"**产率 (Yield)**: {product_yield}%",
        "",
        "#### 反应物 (Reactants)",
        "",
        "| 序号 | 名称 | SMILES |",
        "|:---:|:---|:---|",
    ]
    
    for i, (name, smiles) in enumerate(zip(reactant_names, reactant_smiles), 1):
        display_smiles = format_smiles_for_display(smiles, 50)
        lines.append(f"| {i} | {name} | `{display_smiles}` |")
    
    lines.extend([
        "",
        "#### 产物 (Products)",
        "",
        "| 序号 | 名称 | SMILES |",
        "|:---:|:---|:---|",
    ])
    
    for i, (name, smiles) in enumerate(zip(product_names, product_smiles), 1):
        display_name = name[:60] + "..." if len(name) > 60 else name
        display_smiles = format_smiles_for_display(smiles, 50)
        lines.append(f"| {i} | {display_name} | `{display_smiles}` |")
    
    lines.append("")
    return "\n".join(lines)


def generate_conditions_info(reaction: Dict) -> str:
    """生成反应条件信息"""
    orig = reaction.get("original_reaction", {})
    
    # 催化剂
    catalysts = orig.get("catalysts", {})
    catalyst_smiles = catalysts.get("smiles", [])
    
    # 溶剂
    solvents = orig.get("solvents", {})
    solvent_smiles = solvents.get("smiles", [])
    
    # 电化学参数
    electrochem = orig.get("electrochemistry_params", {})
    
    lines = [
        "### ⚗️ 反应条件",
        "",
    ]
    
    # 催化剂
    if catalyst_smiles:
        lines.extend([
            "#### 催化剂 (Catalysts)",
            "",
        ])
        for i, smiles in enumerate(catalyst_smiles, 1):
            lines.append(f"- `{smiles}`")
        lines.append("")
    
    # 溶剂
    if solvent_smiles:
        lines.extend([
            "#### 溶剂 (Solvents)",
            "",
        ])
        for smiles in solvent_smiles:
            lines.append(f"- `{smiles}`")
        lines.append("")
    
    # 电化学参数
    if electrochem.get("has_electrochemistry"):
        anode = electrochem.get("anode", "N/A")
        cathode = electrochem.get("cathode", "N/A")
        mode = electrochem.get("mode", "N/A")
        current = electrochem.get("current", "N/A")
        potential = electrochem.get("potential", "N/A")
        cell_type = electrochem.get("cell_type", "N/A")
        electrolyte = electrochem.get("electrolyte", "N/A")
        
        anode_cn = translate_electrochemistry_term(anode)
        cathode_cn = translate_electrochemistry_term(cathode)
        mode_cn = translate_electrochemistry_term(mode) if mode else mode
        cell_cn = translate_electrochemistry_term(cell_type) if cell_type else cell_type
        
        lines.extend([
            "#### ⚡ 电化学参数 (Electrochemistry Parameters)",
            "",
            "| 参数 | 值 | 中文说明 |",
            "|:---|:---|:---|",
            f"| 阳极 (Anode) | {anode} | {anode_cn} |",
            f"| 阴极 (Cathode) | {cathode} | {cathode_cn} |",
            f"| 模式 (Mode) | {mode} | {mode_cn} |",
            f"| 电流 (Current) | {current if current else 'N/A'} | - |",
            f"| 电位 (Potential) | {potential if potential else 'N/A'} | - |",
            f"| 电解槽类型 | {cell_type} | {cell_cn} |",
            f"| 电解质 | `{electrolyte}` | - |",
            "",
        ])
    
    return "\n".join(lines)


def generate_mechanism_analysis(reaction: Dict) -> str:
    """生成机理分析部分"""
    analysis = reaction.get("analysis", {})
    
    if not analysis:
        return "\n### ⚠️ 无机理分析数据\n"
    
    mech_analysis = analysis.get("mechanism_analysis", {})
    if not mech_analysis:
        return "\n### ⚠️ 无机理分析数据\n"
    
    overall_desc = mech_analysis.get("overall_description", "")
    steps = mech_analysis.get("steps", [])
    confidence = analysis.get("confidence_score", "N/A")
    notes = analysis.get("notes", "")
    
    lines = [
        "### 🔬 反应机理分析 (Mechanism Analysis)",
        "",
        f"**置信度 (Confidence)**: {confidence}",
        "",
        "#### 总体描述 (Overall Description)",
        "",
        f"> {overall_desc}",
        "",
    ]
    
    # 机理步骤
    if steps:
        lines.extend([
            "#### 🔄 机理步骤 (Mechanism Steps)",
            "",
        ])
        
        for step in steps:
            step_num = step.get("step_number", "?")
            desc = step.get("description", "")
            rxn_smiles = step.get("reaction_smiles", "")
            mech_type = step.get("mechanism_type", "")
            mech_type_cn = translate_mechanism_type(mech_type)
            intermediate = step.get("intermediate_formed", "")
            key_interactions = step.get("key_interactions", "")
            electrochem_factors = step.get("electrochemical_factors", {})
            
            lines.extend([
                f"##### 步骤 {step_num} / Step {step_num}",
                "",
                f"**机理类型**: {mech_type} ({mech_type_cn})",
                "",
                f"**描述**: {desc}",
                "",
            ])
            
            if rxn_smiles:
                lines.extend([
                    "**反应SMILES**:",
                    "",
                    "```",
                    rxn_smiles,
                    "```",
                    "",
                ])
            
            if intermediate:
                lines.append(f"**形成的中间体**: {intermediate}")
                lines.append("")
            
            if key_interactions:
                lines.append(f"**关键相互作用**: {key_interactions}")
                lines.append("")
            
            # 电化学因素
            if electrochem_factors:
                lines.append("**电化学因素**:")
                lines.append("")
                lines.append("| 因素 | 说明 |")
                lines.append("|:---|:---|")
                
                factor_keys = ["electrode_effect", "electrolyte_effect", "solvent_effect", 
                              "potential_effect", "other_factors"]
                factor_names = ["电极效应", "电解质效应", "溶剂效应", "电位效应", "其他因素"]
                
                for key, name in zip(factor_keys, factor_names):
                    if key in electrochem_factors and electrochem_factors[key]:
                        value = electrochem_factors[key]
                        if value and value.lower() not in ["none direct.", "none directly.", "n/a", "none", "none direct"]:
                            lines.append(f"| {name} | {value} |")
                
                lines.append("")
            
            lines.append("")
    
    # 备注
    if notes:
        lines.extend([
            "#### 📝 备注 (Notes)",
            "",
            f"> {notes}",
            "",
        ])
    
    return "\n".join(lines)


def generate_reference_info(reaction: Dict) -> str:
    """生成参考文献信息"""
    orig = reaction.get("original_reaction", {})
    metadata = orig.get("metadata", {})
    
    title = metadata.get("REFERENCETITLE", "")
    author = metadata.get("REFERENCEAUTHOR", "")
    citation = metadata.get("REFERENCECITATION", "")
    
    if not (title or author or citation):
        return ""
    
    lines = [
        "### 📚 参考文献 (Reference)",
        "",
    ]
    
    if title:
        lines.append(f"**标题**: {title}")
        lines.append("")
    if author:
        lines.append(f"**作者**: {author}")
        lines.append("")
    if citation:
        lines.append(f"**引用**: {citation}")
        lines.append("")
    
    return "\n".join(lines)


def generate_full_report(data: Dict, output_path: str) -> None:
    """生成完整的Markdown报告"""
    
    reactions = data.get("analyzed_reactions", [])
    total_reactions = data.get("total_reactions", 0)
    yield_range = data.get("yield_range", "")
    processed_count = data.get("processed_count", 0)
    success_count = data.get("success_count", 0)
    
    # 报告标题
    report_lines = [
        "# 🧪 烯烃电化学反应机理可视化报告",
        "# Alkene Electrochemical Reaction Mechanism Visualization Report",
        "",
        f"**产率范围 (Yield Range)**: {yield_range}%",
        "",
        f"**总反应数**: {total_reactions}",
        "",
        f"**已分析反应数**: {processed_count} (成功: {success_count})",
        "",
        "---",
        "",
        "## 📖 目录 (Table of Contents)",
        "",
        "本报告包含以下反应的详细机理分析：",
        "",
    ]
    
    # 生成目录
    for i, rxn in enumerate(reactions):
        rxn_idx = str(rxn.get("reaction_index", f"未知_{i}"))
        orig = rxn.get("original_reaction", {})
        products = orig.get("products", {})
        yield_val = products.get("yield", "N/A")
        
        report_lines.append(f"- [{i + 1}. {rxn_idx}](#反应-{i + 1}-{rxn_idx.replace('_', '-')}) (产率: {yield_val}%)")
    
    report_lines.extend(["", "---", ""])
    
    # 为每个反应生成详细内容
    for i, rxn in enumerate(reactions):
        print(f"处理反应 {i + 1}/{len(reactions)}: {rxn.get('reaction_index', '')}")
        
        report_lines.append(generate_reaction_header(rxn, i))
        report_lines.append(generate_reaction_info(rxn))
        report_lines.append(generate_conditions_info(rxn))
        report_lines.append(generate_mechanism_analysis(rxn))
        report_lines.append(generate_reference_info(rxn))
        report_lines.append("")
    
    # 添加附录：术语表
    report_lines.extend([
        "---",
        "",
        "## 📘 附录：机理类型术语表 (Appendix: Mechanism Type Glossary)",
        "",
        "| 英文 (English) | 中文 (Chinese) |",
        "|:---|:---|",
    ])
    
    for eng, chn in sorted(MECHANISM_TYPE_TRANSLATIONS.items()):
        report_lines.append(f"| {eng} | {chn} |")
    
    report_lines.extend([
        "",
        "## 📘 附录：电化学术语表 (Appendix: Electrochemistry Glossary)",
        "",
        "| 英文 (English) | 中文 (Chinese) |",
        "|:---|:---|",
    ])
    
    for eng, chn in sorted(ELECTROCHEMISTRY_TRANSLATIONS.items()):
        report_lines.append(f"| {eng} | {chn} |")
    
    report_lines.extend([
        "",
        "---",
        "",
        "*报告生成完毕 / Report generation completed*",
    ])
    
    # 写入文件
    full_report = "\n".join(report_lines)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_report)
    
    print(f"\n✅ 报告已生成: {output_path}")
    print(f"   共处理 {len(reactions)} 个反应")


def main():
    """主函数"""
    # 输入文件路径
    input_file = "alkene_reactions_yield_90to100_analyzed.json"
    
    # 输出文件路径
    output_file = "alkene_reactions_mechanism_report.md"
    
    # 检查输入文件
    if not os.path.exists(input_file):
        print(f"❌ 错误：找不到输入文件 {input_file}")
        return
    
    print(f"📖 读取数据文件: {input_file}")
    
    # 读取JSON数据
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    print(f"   数据读取完成")
    print(f"   - 总反应数: {data.get('total_reactions', 0)}")
    print(f"   - 已分析反应: {data.get('processed_count', 0)}")
    
    # 生成报告
    print(f"\n📝 生成Markdown报告...")
    generate_full_report(data, output_file)


if __name__ == "__main__":
    main()

