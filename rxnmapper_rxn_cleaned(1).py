#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 RXNMapper 对 rxn_cleaned 中的反应进行原子映射

功能：
1. 读取 rxn_cleaned 目录下的所有 JSON 文件
2. 提取 reaction_roles 中的反应物、试剂、溶剂（排除 catalyst 和 ligand）作为输入
3. 提取 products 作为输出
4. 使用 RXNMapper 进行原子映射
5. 保存映射后的反应到输出目录

使用方法:
    python rxnmapper_rxn_cleaned.py [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR] [--batch-size BATCH_SIZE] [--file FILE]
"""

import json
import re
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter
from tqdm import tqdm

from rdkit import Chem
from rxnmapper import BatchedMapper

# 检测 GPU 可用性
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    if CUDA_AVAILABLE:
        GPU_COUNT = torch.cuda.device_count()
        GPU_NAME = torch.cuda.get_device_name(0) if GPU_COUNT > 0 else "Unknown"
    else:
        GPU_COUNT = 0
        GPU_NAME = "None"
except ImportError:
    CUDA_AVAILABLE = False
    GPU_COUNT = 0
    GPU_NAME = "PyTorch not available"


class RxnCleanedMapper:
    """rxn_cleaned 格式反应原子映射器"""
    
    def __init__(self, batch_size: int = 32, device: str = None):
        """
        初始化映射器
        
        Args:
            batch_size: RXNMapper 批处理大小
            device: 设备 ('cuda' 或 'cpu')，None 表示自动检测
        """
        # 设备选择
        if device is None:
            # 自动检测：如果有 GPU 就用 GPU，否则用 CPU
            if CUDA_AVAILABLE:
                self.device = 'cuda'
            else:
                self.device = 'cpu'
        else:
            self.device = device
        
        # RXNMapper 会自动检测并使用 GPU（如果可用）
        self.rxn_mapper = BatchedMapper(batch_size=batch_size)
        self.batch_size = batch_size
        
        # 打印设备信息
        print(f"\n{'='*80}")
        print(f"🔧 设备配置")
        print(f"{'='*80}")
        print(f"CUDA 可用: {'✅ 是' if CUDA_AVAILABLE else '❌ 否'}")
        if CUDA_AVAILABLE:
            print(f"GPU 数量: {GPU_COUNT}")
            print(f"GPU 名称: {GPU_NAME}")
            print(f"使用设备: {self.device}")
        else:
            print(f"使用设备: CPU (GPU 不可用)")
        print(f"{'='*80}\n")
    
    def clean_smiles(self, smiles: str) -> Optional[str]:
        """清理并验证 SMILES"""
        if not smiles:
            return None
        
        try:
            # 移除扩展 SMILES 的额外信息
            smiles = re.sub(r'\s*\|[^|]*\|', '', smiles).strip()
            
            # 验证 SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, canonical=True)
        except:
            return None
    
    def extract_input_smiles(self, reaction_roles: Dict) -> List[str]:
        """
        从 reaction_roles 中提取输入化学物质的 SMILES
        
        包括: reactants + reagents + solvents（排除 catalyst 和 ligand）
        
        Args:
            reaction_roles: reaction_roles 字典
        """
        input_smiles = []
        
        # 1. 添加反应物
        reactants = reaction_roles.get('reactants', [])
        if isinstance(reactants, list):
            for reactant in reactants:
                if isinstance(reactant, dict):
                    smiles = reactant.get('smiles')
                    if smiles:
                        cleaned = self.clean_smiles(smiles)
                        if cleaned:
                            input_smiles.append(cleaned)
        
        # 2. 添加试剂（排除 catalyst 和 ligand）
        reagents = reaction_roles.get('reagents', [])
        if isinstance(reagents, list):
            for reagent in reagents:
                if isinstance(reagent, dict):
                    smiles = reagent.get('smiles')
                    if smiles:
                        cleaned = self.clean_smiles(smiles)
                        if cleaned:
                            input_smiles.append(cleaned)
        
        # 3. 添加溶剂
        solvents = reaction_roles.get('solvent', [])
        if isinstance(solvents, list):
            for solvent in solvents:
                if isinstance(solvent, dict):
                    smiles = solvent.get('smiles')
                    if smiles:
                        cleaned = self.clean_smiles(smiles)
                        if cleaned:
                            input_smiles.append(cleaned)
        
        return input_smiles
    
    def extract_product_smiles(self, reaction_roles: Dict) -> List[str]:
        """从 reaction_roles 中提取产物的 SMILES"""
        products = reaction_roles.get('products', [])
        product_smiles = []
        
        if isinstance(products, list):
            for product in products:
                if isinstance(product, dict):
                    smiles = product.get('smiles')
                    if smiles:
                        cleaned = self.clean_smiles(smiles)
                        if cleaned:
                            product_smiles.append(cleaned)
        
        return product_smiles
    
    def check_atom_conservation(self, reaction_smiles: str) -> Tuple[bool, str]:
        """检查反应中原子守恒"""
        try:
            reactants, products = reaction_smiles.split('>>')
            reactant_mols = [Chem.MolFromSmiles(smi) for smi in reactants.split('.')]
            product_mols = [Chem.MolFromSmiles(smi) for smi in products.split('.')]
            
            if any(mol is None for mol in reactant_mols + product_mols):
                return False, "无法解析 SMILES"
            
            reactant_atoms = Counter()
            for mol in reactant_mols:
                for atom in mol.GetAtoms():
                    reactant_atoms[atom.GetSymbol()] += 1
            
            product_atoms = Counter()
            for mol in product_mols:
                for atom in mol.GetAtoms():
                    product_atoms[atom.GetSymbol()] += 1
            
            # 检查产物中的原子是否都在反应物中
            for atom, count in product_atoms.items():
                if atom not in reactant_atoms or count > reactant_atoms[atom]:
                    return False, f"原子守恒失败: {atom} (产物={count}, 反应物={reactant_atoms.get(atom, 0)})"
            
            return True, "原子守恒通过"
        except Exception as e:
            return False, f"原子守恒检查失败: {str(e)}"
    
    def calculate_missing_atoms(self, mapped_rxn: str) -> int:
        """计算产物中未在反应物中出现的原子数量"""
        if not mapped_rxn or '>>' not in mapped_rxn:
            return -1
        
        try:
            reactants, products = mapped_rxn.split('>>')
            reactant_mappings = set(re.findall(r':(\d+)', reactants))
            product_mappings = set(re.findall(r':(\d+)', products))
            missing_atoms = len(product_mappings - reactant_mappings)
            return missing_atoms
        except:
            return -1
    
    def map_reaction(self, compound: Dict) -> Dict:
        """
        对单个 compound 的反应进行原子映射
        
        Returns:
            映射结果字典，包含原始 compound 数据和映射结果
        """
        result = compound.copy()
        result['mapping_result'] = {
            'status': 'failed',
            'failure_reason': '',
            'mapped_smiles': '',
            'confidence': 0.0,
            'missing_atoms': -1,
            'atom_conservation': False
        }
        
        # 提取 reaction_roles
        reaction_roles = compound.get('reaction_roles', {})
        if not reaction_roles:
            result['mapping_result']['failure_reason'] = '无 reaction_roles 数据'
            return result
        
        # 提取 input 和 products
        input_smiles = self.extract_input_smiles(reaction_roles)
        product_smiles = self.extract_product_smiles(reaction_roles)
        
        if not input_smiles:
            result['mapping_result']['failure_reason'] = '无有效的反应物 SMILES'
            return result
        
        if not product_smiles:
            result['mapping_result']['failure_reason'] = '无有效的产物 SMILES'
            return result
        
        # 构建反应 SMILES
        reactants_str = '.'.join(input_smiles)
        products_str = '.'.join(product_smiles)
        reaction_smiles = f"{reactants_str}>>{products_str}"
        
        # 检查原子守恒
        is_valid, msg = self.check_atom_conservation(reaction_smiles)
        result['mapping_result']['atom_conservation'] = is_valid
        
        if not is_valid:
            result['mapping_result']['failure_reason'] = f'原子守恒检查失败: {msg}'
            # 即使原子不守恒，也尝试映射（可能有些原子来自环境）
        
        # 进行原子映射
        try:
            mapped_result = next(self.rxn_mapper.map_reactions_with_info([reaction_smiles]))
            mapped_rxn = mapped_result['mapped_rxn']
            confidence = mapped_result['confidence']
            
            missing_atoms = self.calculate_missing_atoms(mapped_rxn)
            
            result['mapping_result']['mapped_smiles'] = mapped_rxn
            result['mapping_result']['confidence'] = float(confidence)
            result['mapping_result']['missing_atoms'] = missing_atoms
            
            if missing_atoms == 0 and confidence > 0.5:
                result['mapping_result']['status'] = 'success'
            elif missing_atoms == 0 and confidence > 0.3:
                result['mapping_result']['status'] = 'partial'
                result['mapping_result']['failure_reason'] = f'置信度较低 (置信度={confidence:.4f})'
            else:
                result['mapping_result']['status'] = 'failed'
                if missing_atoms > 0:
                    result['mapping_result']['failure_reason'] = f'原子映射失败 (缺失原子={missing_atoms}, 置信度={confidence:.4f})'
                else:
                    result['mapping_result']['failure_reason'] = f'原子映射失败 (置信度={confidence:.4f})'
        
        except Exception as e:
            result['mapping_result']['failure_reason'] = f'原子映射异常: {str(e)}'
        
        return result
    
    def process_file(self, input_file: Path, output_file: Path) -> Dict:
        """
        处理单个 JSON 文件
        
        Returns:
            统计结果
        """
        print(f"\n{'='*80}")
        print(f"处理文件: {input_file.name}")
        print(f"{'='*80}")
        
        # 读取输入文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        compounds = data.get('compounds', [])
        total_compounds = len(compounds)
        
        print(f"总化合物数: {total_compounds}")
        print(f"批处理大小: {self.batch_size}")
        print(f"{'='*80}\n")
        
        # 批量处理化合物
        mapped_compounds = []
        stats = {
            'total': total_compounds,
            'success': 0,
            'partial': 0,
            'failed': 0,
            'no_reaction_roles': 0,
            'no_input': 0,
            'no_product': 0
        }
        
        # 分批处理
        for i in tqdm(range(0, total_compounds, self.batch_size), desc="处理批次"):
            batch = compounds[i:i+self.batch_size]
            
            for compound in batch:
                mapped_compound = self.map_reaction(compound)
                mapped_compounds.append(mapped_compound)
                
                status = mapped_compound['mapping_result']['status']
                if status == 'success':
                    stats['success'] += 1
                elif status == 'partial':
                    stats['partial'] += 1
                else:
                    stats['failed'] += 1
                    reason = mapped_compound['mapping_result']['failure_reason']
                    if '无 reaction_roles' in reason:
                        stats['no_reaction_roles'] += 1
                    elif '无有效的反应物' in reason:
                        stats['no_input'] += 1
                    elif '无有效的产物' in reason:
                        stats['no_product'] += 1
        
        # 保存结果
        output_data = {
            'document_id': data.get('document_id', ''),
            'source_file': input_file.name,
            'total_compounds_processed': data.get('total_compounds_processed', total_compounds),
            'total_compounds': total_compounds,
            'statistics': stats,
            'mapping_config': {
                'batch_size': self.batch_size,
                'excluded_roles': ['catalyst', 'ligand']
            },
            'compounds': mapped_compounds
        }
        
        # 确保输出目录存在
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*80}")
        print(f"处理完成: {input_file.name}")
        print(f"{'='*80}")
        print(f"总化合物数: {stats['total']}")
        print(f"✅ 成功映射: {stats['success']} ({stats['success']/stats['total']*100:.1f}%)")
        print(f"⚠️  部分成功: {stats['partial']} ({stats['partial']/stats['total']*100:.1f}%)")
        print(f"❌ 失败: {stats['failed']} ({stats['failed']/stats['total']*100:.1f}%)")
        if stats['no_reaction_roles'] > 0:
            print(f"    - 无 reaction_roles: {stats['no_reaction_roles']}")
        if stats['no_input'] > 0:
            print(f"    - 无有效反应物: {stats['no_input']}")
        if stats['no_product'] > 0:
            print(f"    - 无有效产物: {stats['no_product']}")
        print(f"{'='*80}\n")
        
        return stats
    
    def process_all_files(self, input_dir: Path, output_dir: Path, file_pattern: str = None):
        """处理目录下的所有文件"""
        if file_pattern:
            # 只处理指定文件
            input_file = input_dir / file_pattern
            if input_file.exists():
                output_file = output_dir / input_file.name
                self.process_file(input_file, output_file)
            else:
                print(f"❌ 文件不存在: {input_file}")
        else:
            # 处理所有 *_extracted_reaction_roles.json 文件
            input_files = sorted(input_dir.glob('*_extracted_reaction_roles.json'))
            
            if not input_files:
                print(f"❌ 未找到 *_extracted_reaction_roles.json 文件在 {input_dir}")
                return
            
            print(f"\n找到 {len(input_files)} 个文件需要处理\n")
            
            all_stats = {
                'total': 0,
                'success': 0,
                'partial': 0,
                'failed': 0,
                'no_reaction_roles': 0,
                'no_input': 0,
                'no_product': 0
            }
            
            for input_file in input_files:
                output_file = output_dir / input_file.name
                stats = self.process_file(input_file, output_file)
                
                # 累计统计
                for key in all_stats:
                    all_stats[key] += stats[key]
            
            # 打印总体统计
            print(f"\n{'='*80}")
            print(f"所有文件处理完成")
            print(f"{'='*80}")
            print(f"总化合物数: {all_stats['total']}")
            print(f"✅ 成功映射: {all_stats['success']} ({all_stats['success']/all_stats['total']*100:.1f}%)")
            print(f"⚠️  部分成功: {all_stats['partial']} ({all_stats['partial']/all_stats['total']*100:.1f}%)")
            print(f"❌ 失败: {all_stats['failed']} ({all_stats['failed']/all_stats['total']*100:.1f}%)")
            print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description='使用 RXNMapper 对 rxn_cleaned 中的反应进行原子映射')
    parser.add_argument('--input-dir', type=str, default='./rxn_cleaned',
                        help='输入目录（默认: ./rxn_cleaned）')
    parser.add_argument('--output-dir', type=str, default='./rxn_cleaned_rxnmapped',
                        help='输出目录（默认: ./rxn_cleaned_rxnmapped）')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='RXNMapper 批处理大小（默认: 32）')
    parser.add_argument('--file', type=str, default=None,
                        help='只处理指定文件（例如: 10.1002_anie.202316021_1_extracted_reaction_roles.json）')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='指定设备 (cuda/cpu)，默认自动检测')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        return
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建映射器
    mapper = RxnCleanedMapper(
        batch_size=args.batch_size,
        device=args.device
    )
    
    # 处理文件
    mapper.process_all_files(input_dir, output_dir, args.file)


if __name__ == "__main__":
    main()

