"""
=============================================================================
固定条件的反应条件预测脚本
=============================================================================
预设反应式和核心原子映射，固定电极条件，系统性遍历催化剂和试剂

特点：
1. 反应式预先定义在脚本中
2. 固定阳极/阴极，减少化学空间
3. 确保每批预测覆盖所有催化剂和试剂
4. 每批结果实时保存到独立文件夹
"""

import os
import sys
import json
import gc
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Any
from itertools import product
import random

import torch
import numpy as np
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.module4_inference import (
    MappedReactionInput,
    MappedReactionPredictor,
    ReactionCondition,
    PredictionResult,
    ConditionGenerator,
    load_chemical_space,
    format_results_table
)


# ============================================================================
# ██╗   ██╗███████╗███████╗██████╗     ██████╗ ██████╗ ███╗   ██╗███████╗██╗ ██████╗ 
# ██║   ██║██╔════╝██╔════╝██╔══██╗   ██╔════╝██╔═══██╗████╗  ██║██╔════╝██║██╔════╝ 
# ██║   ██║███████╗█████╗  ██████╔╝   ██║     ██║   ██║██╔██╗ ██║█████╗  ██║██║  ███╗
# ██║   ██║╚════██║██╔══╝  ██╔══██╗   ██║     ██║   ██║██║╚██╗██║██╔══╝  ██║██║   ██║
# ╚██████╔╝███████║███████╗██║  ██║   ╚██████╗╚██████╔╝██║ ╚████║██║     ██║╚██████╔╝
#  ╚═════╝ ╚══════╝╚══════╝╚═╝  ╚═╝    ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝     ╚═╝ ╚═════╝ 
#
# 【用户可修改区域】- 以下参数都可以根据需要修改
# ============================================================================

# ---------------------------------------------------------------------------
# 【1. 反应式配置】- 修改你要预测的反应
# ---------------------------------------------------------------------------
PRESET_REACTION = {
    # ★ 原子映射后的反应式SMILES（格式: 反应物>>产物）
    'mapped_smiles': "[CH2:31]=[C:23]([c:25]1[cH:30][cH:29][cH:28][cH:27][cH:26]1)[CH3:24].[CH3:1][c:2]1[cH:33][cH:32][c:5]([S:6]([NH:9][CH2:10][CH2:11][NH:12][S:13]([c:16]2[cH:22][cH:21][c:19]([CH3:20])[cH:18][cH:17]2)(=[O:15])=[O:14])(=[O:8])=[O:7])[cH:4][cH:3]1>>[CH3:1][c:2]1[cH:33][cH:32][c:5]([S:6]([N:9]2[CH2:31][C:23]([c:25]3[cH:30][cH:29][cH:28][cH:27][cH:26]3)([CH3:24])[N:12]([S:13]([c:16]3[cH:22][cH:21][c:19]([CH3:20])[cH:18][cH:17]3)(=[O:15])=[O:14])[CH2:11][CH2:10]2)(=[O:8])=[O:7])[cH:4][cH:3]1",
    
    # ★ 核心原子的映射编号（根据反应式中的 :数字 标记）
    'c1_map': 23,      # 烯烃碳1的映射编号
    'c2_map': 31,      # 烯烃碳2的映射编号
    'conn1_map': 12,   # 与c1连接的新原子映射编号
    'conn2_map': 9     # 与c2连接的新原子映射编号
}

# ---------------------------------------------------------------------------
# 【2. 固定电极条件】- 减少搜索空间
# ---------------------------------------------------------------------------
FIXED_CONDITIONS = {
    # ★ 阳极材料 - 可选: graphite, platinum, carbon, iron, zinc, magnesium 等
    'anode': 'graphite',
    
    # ★ 阴极材料 - 可选: platinum, stainless steel, nickel foam, graphite, copper 等
    'cathode': 'platinum',
    
    # ★ 电化学模式 - 可选: 'CCE' (恒流电解) 或 'CPE' (恒电位电解)
    'mode': 'CCE'
}

# ---------------------------------------------------------------------------
# 【3. 化学空间大小】- 控制搜索范围
# ---------------------------------------------------------------------------
# ★ 溶剂数量（从化学空间文件中选取前N种）
SOLVENT_COUNT = 25

# ★ 电解质数量（从化学空间文件中选取前N种）
ELECTROLYTE_COUNT = 5

# 如果想手动指定溶剂/电解质，取消注释并填写：
# SELECTED_SOLVENTS = [
#     ('MeCN', 'CC#N'),
#     ('DMF', 'CN(C)C=O'),
#     ('DMSO', 'CS(=O)C'),
# ]
# SELECTED_ELECTROLYTES = [
#     ('TBABF4', '[B-](F)(F)(F)F.CCCC[N+](CCCC)(CCCC)CCCC'),
#     ('LiClO4', '[Li+].[O-]Cl(=O)(=O)=O'),
# ]

# 设为None时从化学空间文件自动加载
SELECTED_SOLVENTS = None
SELECTED_ELECTROLYTES = None

# ---------------------------------------------------------------------------
# 【4. 预测参数】- 控制预测行为
# ---------------------------------------------------------------------------
PREDICTION_CONFIG = {
    # 模型和词典路径（一般不需要修改）
    'model_path': 'models/best_gat_model.pt',
    'vocab_path': 'processed/vocab.pkl',
    'chemical_space_file': 'processed/chemical_space.json',
    
    # ★ 模型推理批大小（GPU显存不足时可减小）
    'batch_size': 128,
    
    # ★ 每批保留的Top K结果
    'top_k_per_batch': 50,
    
    # ★ 最终返回的Top K结果
    'final_top_k': 10,
}

# ---------------------------------------------------------------------------
# 【5. 分批策略】- 控制如何遍历催化剂和试剂
# ---------------------------------------------------------------------------
# ★ 每批处理的催化剂数量（总共141种）
# 注意：你的内存只有16GB，一次性处理全部会导致内存溢出！
# 推荐值：20-30（内存16GB）/ 50-70（内存32GB）
CATALYSTS_PER_BATCH = 20

# ★ 每批处理的试剂数量（总共242种）
# 推荐值：30-50（内存16GB）/ 80-120（内存32GB）
REAGENTS_PER_BATCH = 30

# ============================================================================
# 【配置结束】- 以下代码一般不需要修改
# ============================================================================


# ============================================================================
# 固定条件预测器
# ============================================================================

class FixedConditionPredictor:
    """
    固定部分条件的预测器
    
    系统性遍历催化剂和试剂，每批确保覆盖
    """
    
    def __init__(
        self,
        model_path: str,
        vocab_path: str,
        chemical_space_file: str,
        fixed_anode: str,
        fixed_cathode: str,
        fixed_mode: str = 'CCE',
        solvents: List[Tuple[str, str]] = None,
        electrolytes: List[Tuple[str, str]] = None,
        solvent_count: int = 40,
        electrolyte_count: int = 10,
        log_dir: str = 'logs'
    ):
        self.fixed_anode = fixed_anode
        self.fixed_cathode = fixed_cathode
        self.fixed_mode = fixed_mode
        
        # 创建日志目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = Path(log_dir) / f"fixed_prediction_{self.timestamp}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 配置日志
        self._setup_logging()
        
        # 加载化学空间
        self.chemical_space = load_chemical_space(chemical_space_file)
        
        # 使用指定或从化学空间加载溶剂/电解质
        if solvents is not None:
            self.solvents = solvents
        else:
            self.solvents = list(self.chemical_space['solvents'].items())[:solvent_count]
        
        if electrolytes is not None:
            self.electrolytes = electrolytes
        else:
            self.electrolytes = list(self.chemical_space['electrolytes'].items())[:electrolyte_count]
        
        # 保留完整的催化剂和试剂
        self.catalysts = list(self.chemical_space['catalysts'].items())
        self.reagents = list(self.chemical_space['reagents'].items())
        
        self.logger.info(f"化学空间配置:")
        self.logger.info(f"  固定阳极: {fixed_anode}")
        self.logger.info(f"  固定阴极: {fixed_cathode}")
        self.logger.info(f"  固定模式: {fixed_mode}")
        self.logger.info(f"  溶剂: {len(self.solvents)} 种")
        self.logger.info(f"  电解质: {len(self.electrolytes)} 种")
        self.logger.info(f"  催化剂: {len(self.catalysts)} 种 (完整)")
        self.logger.info(f"  试剂: {len(self.reagents)} 种 (完整)")
        
        # 计算总组合数
        total = len(self.solvents) * len(self.electrolytes) * len(self.catalysts) * len(self.reagents)
        self.logger.info(f"  理论组合数: {total:,}")
        
        # 检测并显示CUDA状态
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            self.logger.info(f"🚀 GPU加速已启用: {gpu_name} ({gpu_memory:.1f} GB)")
        else:
            self.logger.info(f"⚠️ 使用CPU计算（无CUDA）")
        
        # 初始化预测器（自动使用CUDA）
        self.predictor = MappedReactionPredictor(
            model_path=model_path,
            vocab_path=vocab_path,
            chemical_space_file=chemical_space_file,
            logger=self.logger,
            device=self.device  # 显式传递设备
        )
    
    def _setup_logging(self):
        """配置日志"""
        self.logger = logging.getLogger(f'FixedPredictor_{self.timestamp}')
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []
        
        # 文件handler
        log_file = self.log_dir / "prediction.log"
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(file_handler)
        
        # 控制台handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
        self.logger.addHandler(console_handler)
    
    def generate_batch_conditions(
        self,
        catalyst_idx_start: int,
        catalyst_idx_end: int,
        reagent_idx_start: int,
        reagent_idx_end: int
    ) -> List[ReactionCondition]:
        """
        生成一批条件组合（优化版：使用itertools.product加速）
        
        覆盖指定范围的催化剂和试剂，与所有溶剂/电解质组合
        """
        catalysts_batch = self.catalysts[catalyst_idx_start:catalyst_idx_end]
        reagents_batch = self.reagents[reagent_idx_start:reagent_idx_end]
        
        # 使用列表推导式+product，比嵌套循环更快
        conditions = [
            ReactionCondition(
                anode=self.fixed_anode,
                cathode=self.fixed_cathode,
                solvent_name=solv[0],
                solvent_smiles=solv[1],
                electrolyte_name=elec[0],
                electrolyte_smiles=elec[1],
                reagent_name=reag[0],
                reagent_smiles=reag[1],
                catalyst_name=cat[0],
                catalyst_smiles=cat[1],
                mode=self.fixed_mode
            )
            for cat, reag, solv, elec in product(
                catalysts_batch, reagents_batch, self.solvents, self.electrolytes
            )
        ]
        
        return conditions
    
    def predict_systematic(
        self,
        mapped_input: MappedReactionInput,
        catalysts_per_batch: int = 20,
        reagents_per_batch: int = 30,
        top_k_per_batch: int = 10,
        final_top_k: int = 10,
        inference_batch_size: int = 128
    ) -> List[PredictionResult]:
        """
        系统性分批预测
        
        Args:
            mapped_input: 反应输入
            catalysts_per_batch: 每批处理的催化剂数
            reagents_per_batch: 每批处理的试剂数
            top_k_per_batch: 每批保留的Top K
            final_top_k: 最终返回的Top K
            inference_batch_size: 模型推理批大小
        """
        # 构建基础图
        self.logger.info("构建分子图...")
        result = self.predictor.build_graph_from_mapped(mapped_input)
        if result is None:
            self.logger.error("图构建失败")
            return []
        
        base_data, core_indices = result
        self.logger.info(f"产物图节点数: {base_data.x.size(0)}")
        self.logger.info(f"核心原子索引: {core_indices}")
        
        # 计算批次
        num_catalyst_batches = (len(self.catalysts) + catalysts_per_batch - 1) // catalysts_per_batch
        num_reagent_batches = (len(self.reagents) + reagents_per_batch - 1) // reagents_per_batch
        total_batches = num_catalyst_batches * num_reagent_batches
        
        self.logger.info(f"\n分批预测配置:")
        self.logger.info(f"  催化剂批次: {num_catalyst_batches} (每批 {catalysts_per_batch} 种)")
        self.logger.info(f"  试剂批次: {num_reagent_batches} (每批 {reagents_per_batch} 种)")
        self.logger.info(f"  总批次数: {total_batches}")
        
        # 存储所有批次的最佳结果
        all_batch_winners = []
        batch_idx = 0
        
        for cat_batch in range(num_catalyst_batches):
            cat_start = cat_batch * catalysts_per_batch
            cat_end = min(cat_start + catalysts_per_batch, len(self.catalysts))
            
            for reag_batch in range(num_reagent_batches):
                reag_start = reag_batch * reagents_per_batch
                reag_end = min(reag_start + reagents_per_batch, len(self.reagents))
                
                batch_idx += 1
                self.logger.info(f"\n{'='*60}")
                self.logger.info(f"批次 {batch_idx}/{total_batches}")
                self.logger.info(f"  催化剂: {cat_start+1}-{cat_end} / {len(self.catalysts)}")
                self.logger.info(f"  试剂: {reag_start+1}-{reag_end} / {len(self.reagents)}")
                
                # 生成当前批次条件
                conditions = self.generate_batch_conditions(
                    cat_start, cat_end, reag_start, reag_end
                )
                self.logger.info(f"  条件数: {len(conditions):,}")
                
                # 预测
                batch_results = self.predictor.predict_batch(
                    base_data, conditions, inference_batch_size
                )
                
                # 排序并保留Top K
                batch_results.sort(key=lambda x: x[1], reverse=True)
                top_results = batch_results[:top_k_per_batch]
                
                # 记录最佳结果
                if top_results:
                    best_cond, best_yield = top_results[0]
                    self.logger.info(f"  最佳产率: {best_yield:.1f}%")
                    self.logger.info(f"    催化剂: {best_cond.catalyst_name}")
                    self.logger.info(f"    试剂: {best_cond.reagent_name}")
                    self.logger.info(f"    溶剂: {best_cond.solvent_name}")
                    
                    all_batch_winners.extend(top_results)
                
                # 保存当前批次结果
                self._save_batch_results(batch_idx, top_results, cat_start, cat_end, reag_start, reag_end)
                
                # 清理内存
                del conditions
                del batch_results
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # 汇总所有批次结果
        self.logger.info(f"\n{'='*60}")
        self.logger.info("汇总所有批次结果...")
        self.logger.info(f"共收集 {len(all_batch_winners)} 个候选条件")
        
        # 最终排序
        all_batch_winners.sort(key=lambda x: x[1], reverse=True)
        
        # 多样性筛选
        final_selected = self._diversity_selection(all_batch_winners, final_top_k)
        
        # 封装结果
        final_results = []
        for rank, (cond, pred_yield) in enumerate(final_selected, 1):
            result = PredictionResult(
                condition=cond,
                predicted_yield=pred_yield,
                rank=rank
            )
            final_results.append(result)
        
        # 保存最终结果
        self._save_final_results(final_results, mapped_input)
        
        return final_results
    
    def _diversity_selection(
        self,
        results: List[Tuple[ReactionCondition, float]],
        top_k: int
    ) -> List[Tuple[ReactionCondition, float]]:
        """多样性筛选"""
        selected = []
        seen_catalysts = set()
        seen_reagents = set()
        seen_solvents = set()
        
        # 第一轮：优先多样性
        for cond, pred in results:
            if len(selected) >= top_k // 2:
                break
            
            is_new = (
                cond.catalyst_name not in seen_catalysts or
                cond.reagent_name not in seen_reagents or
                cond.solvent_name not in seen_solvents
            )
            
            if is_new or len(selected) == 0:
                selected.append((cond, pred))
                seen_catalysts.add(cond.catalyst_name)
                seen_reagents.add(cond.reagent_name)
                seen_solvents.add(cond.solvent_name)
        
        # 第二轮：补充高产率
        for cond, pred in results:
            if len(selected) >= top_k:
                break
            if (cond, pred) not in selected:
                selected.append((cond, pred))
        
        return selected
    
    def _save_batch_results(
        self,
        batch_idx: int,
        results: List[Tuple[ReactionCondition, float]],
        cat_start: int,
        cat_end: int,
        reag_start: int,
        reag_end: int
    ):
        """保存单批次结果"""
        batch_file = self.log_dir / f"batch_{batch_idx:03d}.json"
        
        output = {
            'batch_idx': batch_idx,
            'timestamp': datetime.now().isoformat(),
            'range': {
                'catalyst_range': f"{cat_start+1}-{cat_end}",
                'reagent_range': f"{reag_start+1}-{reag_end}"
            },
            'fixed_conditions': {
                'anode': self.fixed_anode,
                'cathode': self.fixed_cathode,
                'mode': self.fixed_mode
            },
            'top_results': [
                {
                    'rank': i + 1,
                    'predicted_yield': float(pred),
                    'catalyst': cond.catalyst_name,
                    'reagent': cond.reagent_name,
                    'solvent': cond.solvent_name,
                    'electrolyte': cond.electrolyte_name
                }
                for i, (cond, pred) in enumerate(results)
            ]
        }
        
        with open(batch_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
    
    def _save_final_results(
        self,
        results: List[PredictionResult],
        mapped_input: MappedReactionInput
    ):
        """保存最终结果"""
        # 保存JSON
        json_file = self.log_dir / "final_results.json"
        output = {
            'timestamp': self.timestamp,
            'input': {
                'mapped_smiles': mapped_input.mapped_smiles,
                'c1_map': mapped_input.c1_atom_map,
                'c2_map': mapped_input.c2_atom_map,
                'conn1_map': mapped_input.conn1_atom_map,
                'conn2_map': mapped_input.conn2_atom_map
            },
            'fixed_conditions': {
                'anode': self.fixed_anode,
                'cathode': self.fixed_cathode,
                'mode': self.fixed_mode
            },
            'predictions': [r.to_dict() for r in results]
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        # 打印汇总表格
        self.logger.info("\n" + "=" * 80)
        self.logger.info("【最终预测结果】")
        self.logger.info("=" * 80)
        
        self.logger.info(f"\n固定条件:")
        self.logger.info(f"  阳极: {self.fixed_anode}")
        self.logger.info(f"  阴极: {self.fixed_cathode}")
        self.logger.info(f"  模式: {self.fixed_mode}")
        
        self.logger.info(f"\nTop {len(results)} 推荐条件:")
        self.logger.info("-" * 80)
        
        for result in results:
            cond = result.condition
            self.logger.info(f"\n排名 #{result.rank} - 预测产率: {result.predicted_yield:.1f}%")
            self.logger.info(f"  催化剂: {cond.catalyst_name}")
            self.logger.info(f"  试剂: {cond.reagent_name}")
            self.logger.info(f"  溶剂: {cond.solvent_name} ({cond.solvent_smiles})")
            self.logger.info(f"  电解质: {cond.electrolyte_name}")
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info(f"结果已保存到: {self.log_dir}")
        self.logger.info("=" * 80)


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("  固定条件反应条件预测")
    print("  预设反应式 + 固定电极 + 系统性遍历催化剂/试剂")
    print("=" * 70)
    
    # 创建反应输入
    mapped_input = MappedReactionInput(
        mapped_smiles=PRESET_REACTION['mapped_smiles'],
        c1_atom_map=PRESET_REACTION['c1_map'],
        c2_atom_map=PRESET_REACTION['c2_map'],
        conn1_atom_map=PRESET_REACTION['conn1_map'],
        conn2_atom_map=PRESET_REACTION['conn2_map']
    )
    
    print(f"\n预设反应式:")
    print(f"  产物SMILES: {mapped_input.get_product_smiles()[:80]}...")
    print(f"  核心原子: c1={PRESET_REACTION['c1_map']}, c2={PRESET_REACTION['c2_map']}")
    print(f"  连接原子: conn1={PRESET_REACTION['conn1_map']}, conn2={PRESET_REACTION['conn2_map']}")
    
    print(f"\n固定条件:")
    print(f"  阳极: {FIXED_CONDITIONS['anode']}")
    print(f"  阴极: {FIXED_CONDITIONS['cathode']}")
    print(f"  模式: {FIXED_CONDITIONS['mode']}")
    
    # 初始化预测器
    predictor = FixedConditionPredictor(
        model_path=PREDICTION_CONFIG['model_path'],
        vocab_path=PREDICTION_CONFIG['vocab_path'],
        chemical_space_file=PREDICTION_CONFIG['chemical_space_file'],
        fixed_anode=FIXED_CONDITIONS['anode'],
        fixed_cathode=FIXED_CONDITIONS['cathode'],
        fixed_mode=FIXED_CONDITIONS['mode'],
        solvents=SELECTED_SOLVENTS,
        electrolytes=SELECTED_ELECTROLYTES,
        solvent_count=SOLVENT_COUNT,
        electrolyte_count=ELECTROLYTE_COUNT
    )
    
    # 执行预测
    results = predictor.predict_systematic(
        mapped_input=mapped_input,
        catalysts_per_batch=CATALYSTS_PER_BATCH,
        reagents_per_batch=REAGENTS_PER_BATCH,
        top_k_per_batch=PREDICTION_CONFIG['top_k_per_batch'],
        final_top_k=PREDICTION_CONFIG['final_top_k'],
        inference_batch_size=PREDICTION_CONFIG['batch_size']
    )
    
    # 打印结果表格
    if results:
        print("\n" + format_results_table(results))
    
    return results


if __name__ == "__main__":
    main()

