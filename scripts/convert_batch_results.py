"""
转换批次预测结果：将化合物编号替换为实际的名称和SMILES
生成新的JSON文件和汇总的Markdown报告
"""

import os
import json
from pathlib import Path
from datetime import datetime

# 源文件夹和输出文件夹
SOURCE_DIR = Path("logs/fixed_prediction_20260116_205119")
OUTPUT_DIR = Path("logs/fixed_prediction_20260116_205119_detailed")
CHEMICAL_SPACE_FILE = Path("processed/chemical_space copy.json")

def load_chemical_space():
    """加载化学空间映射"""
    with open(CHEMICAL_SPACE_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_chemical_info(chem_space, category, key):
    """获取化合物信息"""
    if category in chem_space and key in chem_space[category]:
        smiles = chem_space[category][key]
        # 尝试获取更友好的名称
        return {
            'id': key,
            'smiles': smiles,
            'name': get_common_name(smiles, key)
        }
    return {'id': key, 'smiles': 'Unknown', 'name': key}

def get_common_name(smiles, key):
    """根据SMILES获取常见名称"""
    # 常见化合物名称映射
    common_names = {
        # 溶剂
        'CO': 'MeOH (甲醇)',
        'CC#N': 'MeCN (乙腈)',
        'C[S](C)=O': 'DMSO (二甲基亚砜)',
        'CN(C)C=O': 'DMF (二甲基甲酰胺)',
        'C1CCOC1': 'THF (四氢呋喃)',
        'CC(C)=O': 'Acetone (丙酮)',
        'CCOCC': 'Et2O (乙醚)',
        'C(Cl)Cl': 'DCM (二氯甲烷)',
        'ClCCCl': '1,2-DCE (1,2-二氯乙烷)',
        'OC(C(F)(F)F)C(F)(F)F': 'HFIP (六氟异丙醇)',
        'C(C(F)(F)F)O': 'TFE (三氟乙醇)',
        'C[N+](=O)[O-]': 'MeNO2 (硝基甲烷)',
        'c1ccncc1': 'Pyridine (吡啶)',
        'CCO': 'EtOH (乙醇)',
        'CC(C)O': 'iPrOH (异丙醇)',
        'CN1CCCC1=O': 'NMP (N-甲基吡咯烷酮)',
        'CCOC(=O)C': 'EtOAc (乙酸乙酯)',
        'CC(O)=O': 'AcOH (乙酸)',
        'C1COCCO1': '1,4-Dioxane (1,4-二噁烷)',
        'COCCOC': 'DME (乙二醇二甲醚)',
        'Cc1ccccc1': 'Toluene (甲苯)',
        'CN(C)[P](=O)(N(C)C)N(C)C': 'HMPA',
        'CC(=O)N(C)C': 'DMAc (二甲基乙酰胺)',
        'CC(C)(C)OC': 'MTBE (甲基叔丁基醚)',
        'CC1COC(=O)O1': 'PC (碳酸丙烯酯)',
        
        # 电解质
        '[B-](F)(F)(F)F.CCCC[N+](CCCC)(CCCC)CCCC': 'TBABF4 (四丁基四氟硼酸铵)',
        'CCCC[N+](CCCC)(CCCC)CCCC.F[P-](F)(F)(F)(F)F': 'TBAPF6 (四丁基六氟磷酸铵)',
        '[Li+].[O-]Cl(=O)(=O)=O': 'LiClO4 (高氯酸锂)',
        'CCCC[N+](CCCC)(CCCC)CCCC.[O-]Cl(=O)(=O)=O': 'TBAClO4 (四丁基高氯酸铵)',
        'CCCC[N+](CCCC)(CCCC)CCCC.[I-]': 'TBAI (四丁基碘化铵)',
        '[B-](F)(F)(F)F.CC[N+](CC)(CC)CC': 'TEABF4 (四乙基四氟硼酸铵)',
        
        # 催化剂
        '[Fe++].[cH-]1cccc1.[cH-]2cccc2': 'Ferrocene (二茂铁)',
        'CC(=O)[O-].CC(=O)[O-].[Co+2]': 'Co(OAc)2 (乙酸钴)',
        'Cl[Fe](Cl)Cl': 'FeCl3 (三氯化铁)',
        '[Pt]': 'Pt (铂)',
        '[K+].[I-]': 'KI (碘化钾)',
        'CC(=O)O': 'AcOH (乙酸)',
        'c1ccc(nc1)c2ccccn2': '2,2\'-Bipyridine (联吡啶)',
        '[NH4+].[I-]': 'NH4I (碘化铵)',
        '[Na+].[I-]': 'NaI (碘化钠)',
        'Cl[Fe]Cl': 'FeCl2 (二氯化铁)',
        '[Na+].[Br-]': 'NaBr (溴化钠)',
        'Ic1ccccc1': 'PhI (碘苯)',
        '[Ni](Br)Br': 'NiBr2 (溴化镍)',
        '[Cl-].[Cl-].[Co+2]': 'CoCl2 (氯化钴)',
        
        # 试剂
        'O=O': 'O2 (氧气)',
        'Cl': 'HCl (盐酸)',
        '[K+].CC(C)(C)[O-]': 'KOtBu (叔丁醇钾)',
        '[K+].[Br-]': 'KBr (溴化钾)',
        '[NH4+].[I-]': 'NH4I (碘化铵)',
        'CCN(CC)CC': 'Et3N (三乙胺)',
        'c1ccc(cc1)P(c2ccccc2)c3ccccc3': 'PPh3 (三苯基膦)',
        'P(Cl)(Cl)Cl': 'PCl3 (三氯化磷)',
        '[OH-].[Na+]': 'NaOH (氢氧化钠)',
        '[OH-].[K+]': 'KOH (氢氧化钾)',
        'OO': 'H2O2 (过氧化氢)',
        'II': 'I2 (碘)',
        '[F-].[Cs+]': 'CsF (氟化铯)',
        'F[P-](F)(F)(F)(F)F.[K+]': 'KPF6',
        '[H+].[B-](F)(F)(F)F': 'HBF4 (四氟硼酸)',
        '[Si]': 'Si (硅)',
        '[BH4-].[Na+]': 'NaBH4 (硼氢化钠)',
    }
    
    if smiles in common_names:
        return common_names[smiles]
    return key

def convert_batch_file(batch_file, chem_space, output_dir):
    """转换单个批次文件"""
    with open(batch_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换结果
    converted_results = []
    for result in data['top_results']:
        catalyst_info = get_chemical_info(chem_space, 'catalysts', result['catalyst'])
        reagent_info = get_chemical_info(chem_space, 'reagents', result['reagent'])
        solvent_info = get_chemical_info(chem_space, 'solvents', result['solvent'])
        electrolyte_info = get_chemical_info(chem_space, 'electrolytes', result['electrolyte'])
        
        converted_results.append({
            'rank': result['rank'],
            'predicted_yield': round(result['predicted_yield'], 2),
            'catalyst': catalyst_info,
            'reagent': reagent_info,
            'solvent': solvent_info,
            'electrolyte': electrolyte_info
        })
    
    # 创建新的数据结构
    converted_data = {
        'batch_idx': data['batch_idx'],
        'timestamp': data['timestamp'],
        'range': data['range'],
        'fixed_conditions': data['fixed_conditions'],
        'top_results': converted_results
    }
    
    # 保存
    output_file = output_dir / batch_file.name
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, indent=2, ensure_ascii=False)
    
    return converted_data

def generate_markdown_report(all_batches, output_dir, chem_space):
    """生成汇总Markdown报告"""
    
    # 收集所有最佳结果
    all_top_results = []
    for batch in all_batches:
        for result in batch['top_results'][:5]:  # 每批取前5
            all_top_results.append({
                'batch_idx': batch['batch_idx'],
                'result': result
            })
    
    # 按产率排序
    all_top_results.sort(key=lambda x: x['result']['predicted_yield'], reverse=True)
    
    # 生成报告
    report = []
    report.append("# 🧪 反应条件预测结果汇总报告")
    report.append("")
    report.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # 固定条件
    report.append("## 📌 固定条件")
    report.append("")
    report.append("| 参数 | 值 |")
    report.append("|------|-----|")
    report.append(f"| 阳极 | {all_batches[0]['fixed_conditions']['anode']} |")
    report.append(f"| 阴极 | {all_batches[0]['fixed_conditions']['cathode']} |")
    report.append(f"| 电化学模式 | {all_batches[0]['fixed_conditions']['mode']} |")
    report.append("")
    
    # 全局Top 20
    report.append("## 🏆 全局最优条件 Top 20")
    report.append("")
    report.append("| 排名 | 预测产率 | 催化剂 | 试剂 | 溶剂 | 电解质 | 批次 |")
    report.append("|------|----------|--------|------|------|--------|------|")
    
    seen = set()  # 去重
    rank = 0
    for item in all_top_results:
        r = item['result']
        key = (r['catalyst']['smiles'], r['reagent']['smiles'], 
               r['solvent']['smiles'], r['electrolyte']['smiles'])
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        if rank > 20:
            break
        
        report.append(f"| {rank} | **{r['predicted_yield']:.1f}%** | "
                     f"{r['catalyst']['name']} | {r['reagent']['name']} | "
                     f"{r['solvent']['name']} | {r['electrolyte']['name']} | "
                     f"#{item['batch_idx']} |")
    
    report.append("")
    
    # 详细条件信息
    report.append("## 📋 Top 10 详细条件信息")
    report.append("")
    
    seen = set()
    rank = 0
    for item in all_top_results:
        r = item['result']
        key = (r['catalyst']['smiles'], r['reagent']['smiles'], 
               r['solvent']['smiles'], r['electrolyte']['smiles'])
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        if rank > 10:
            break
        
        report.append(f"### 🥇 排名 #{rank} - 预测产率: {r['predicted_yield']:.1f}%")
        report.append("")
        report.append("| 组分 | 名称/ID | SMILES |")
        report.append("|------|---------|--------|")
        report.append(f"| **催化剂** | {r['catalyst']['name']} | `{r['catalyst']['smiles']}` |")
        report.append(f"| **试剂** | {r['reagent']['name']} | `{r['reagent']['smiles']}` |")
        report.append(f"| **溶剂** | {r['solvent']['name']} | `{r['solvent']['smiles']}` |")
        report.append(f"| **电解质** | {r['electrolyte']['name']} | `{r['electrolyte']['smiles']}` |")
        report.append("")
    
    # 各批次汇总
    report.append("## 📊 各批次最佳结果")
    report.append("")
    report.append("| 批次 | 催化剂范围 | 试剂范围 | 最佳产率 | 最佳催化剂 | 最佳试剂 |")
    report.append("|------|------------|----------|----------|------------|----------|")
    
    for batch in all_batches:
        best = batch['top_results'][0] if batch['top_results'] else None
        if best:
            report.append(f"| {batch['batch_idx']} | {batch['range']['catalyst_range']} | "
                         f"{batch['range']['reagent_range']} | **{best['predicted_yield']:.1f}%** | "
                         f"{best['catalyst']['name']} | {best['reagent']['name']} |")
    
    report.append("")
    
    # 统计信息
    report.append("## 📈 统计信息")
    report.append("")
    
    # 催化剂出现频率
    catalyst_freq = {}
    for item in all_top_results[:50]:
        cat = item['result']['catalyst']['name']
        catalyst_freq[cat] = catalyst_freq.get(cat, 0) + 1
    
    report.append("### 高频催化剂 (Top 50结果中)")
    report.append("")
    report.append("| 催化剂 | 出现次数 |")
    report.append("|--------|----------|")
    for cat, count in sorted(catalyst_freq.items(), key=lambda x: -x[1])[:10]:
        report.append(f"| {cat} | {count} |")
    
    report.append("")
    
    # 试剂出现频率
    reagent_freq = {}
    for item in all_top_results[:50]:
        reag = item['result']['reagent']['name']
        reagent_freq[reag] = reagent_freq.get(reag, 0) + 1
    
    report.append("### 高频试剂 (Top 50结果中)")
    report.append("")
    report.append("| 试剂 | 出现次数 |")
    report.append("|------|----------|")
    for reag, count in sorted(reagent_freq.items(), key=lambda x: -x[1])[:10]:
        report.append(f"| {reag} | {count} |")
    
    report.append("")
    
    # 溶剂出现频率
    solvent_freq = {}
    for item in all_top_results[:50]:
        solv = item['result']['solvent']['name']
        solvent_freq[solv] = solvent_freq.get(solv, 0) + 1
    
    report.append("### 高频溶剂 (Top 50结果中)")
    report.append("")
    report.append("| 溶剂 | 出现次数 |")
    report.append("|------|----------|")
    for solv, count in sorted(solvent_freq.items(), key=lambda x: -x[1])[:10]:
        report.append(f"| {solv} | {count} |")
    
    report.append("")
    report.append("---")
    report.append("*报告由 ML4Akyl-Bifun 自动生成*")
    
    # 保存
    report_file = output_dir / "prediction_report.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    return report_file

def main():
    """主函数"""
    print("=" * 60)
    print("  批次预测结果转换工具")
    print("  将化合物编号转换为实际名称和SMILES")
    print("=" * 60)
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {OUTPUT_DIR}")
    
    # 加载化学空间
    print("\n加载化学空间映射...")
    chem_space = load_chemical_space()
    print(f"  溶剂: {len(chem_space['solvents'])} 种")
    print(f"  电解质: {len(chem_space['electrolytes'])} 种")
    print(f"  催化剂: {len(chem_space['catalysts'])} 种")
    print(f"  试剂: {len(chem_space['reagents'])} 种")
    
    # 查找所有批次文件
    batch_files = sorted(SOURCE_DIR.glob("batch_*.json"))
    print(f"\n找到 {len(batch_files)} 个批次文件")
    
    # 转换每个文件
    all_batches = []
    for batch_file in batch_files:
        print(f"  转换: {batch_file.name}")
        converted = convert_batch_file(batch_file, chem_space, OUTPUT_DIR)
        all_batches.append(converted)
    
    # 生成Markdown报告
    print("\n生成汇总报告...")
    report_file = generate_markdown_report(all_batches, OUTPUT_DIR, chem_space)
    print(f"  报告: {report_file}")
    
    print("\n" + "=" * 60)
    print("✅ 转换完成!")
    print(f"  JSON文件: {len(batch_files)} 个")
    print(f"  报告文件: prediction_report.md")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()

