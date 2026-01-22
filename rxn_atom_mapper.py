#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的反应原子映射工具

功能：
- 输入反应式 SMILES（格式: 反应物>>产物 或 反应物.反应物>>产物）
- 使用 RXNMapper 进行原子映射
- 输出带原子编号的映射结果

使用方法:
    # 命令行模式
    python rxn_atom_mapper.py "CC=CC>>CC(C)C"
    python rxn_atom_mapper.py --interactive  # 交互式模式
    python rxn_atom_mapper.py --file reactions.txt  # 从文件读取

    # Python 调用
    from rxn_atom_mapper import map_reaction
    result = map_reaction("CC=CC>>CC(C)C")
"""

import re
import argparse
from typing import Dict, List, Optional, Tuple
from collections import Counter

from rdkit import Chem
from rxnmapper import BatchedMapper

# 检测 GPU 可用性
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"
except ImportError:
    CUDA_AVAILABLE = False
    GPU_NAME = "CPU (PyTorch not available)"


class ReactionMapper:
    """反应原子映射器"""
    
    _instance = None
    _mapper = None
    
    def __new__(cls, batch_size: int = 10):
        """单例模式，避免重复初始化模型"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, batch_size: int = 10):
        if self._mapper is None:
            print(f"🔧 初始化 RXNMapper...")
            print(f"   设备: {'GPU - ' + GPU_NAME if CUDA_AVAILABLE else 'CPU'}")
            self._mapper = BatchedMapper(batch_size=batch_size)
            print(f"✅ 初始化完成\n")
    
    def clean_smiles(self, smiles: str) -> Optional[str]:
        """清理并验证 SMILES"""
        if not smiles:
            return None
        try:
            # 移除扩展 SMILES 的额外信息
            smiles = re.sub(r'\s*\|[^|]*\|', '', smiles).strip()
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, canonical=True)
        except:
            return None
    
    def validate_reaction_smiles(self, reaction_smiles: str) -> Tuple[bool, str]:
        """
        验证反应 SMILES 格式
        
        Args:
            reaction_smiles: 反应 SMILES，格式如 "A.B>>C" 或 "A>>B"
        
        Returns:
            (是否有效, 错误信息)
        """
        if not reaction_smiles:
            return False, "反应 SMILES 为空"
        
        if '>>' not in reaction_smiles:
            return False, "缺少 '>>' 分隔符，正确格式: 反应物>>产物"
        
        parts = reaction_smiles.split('>>')
        if len(parts) != 2:
            return False, "格式错误，应只有一个 '>>'"
        
        reactants, products = parts
        if not reactants.strip():
            return False, "反应物为空"
        if not products.strip():
            return False, "产物为空"
        
        # 验证所有 SMILES
        for smi in reactants.split('.'):
            if smi.strip():
                mol = Chem.MolFromSmiles(smi.strip())
                if mol is None:
                    return False, f"无效的反应物 SMILES: {smi}"
        
        for smi in products.split('.'):
            if smi.strip():
                mol = Chem.MolFromSmiles(smi.strip())
                if mol is None:
                    return False, f"无效的产物 SMILES: {smi}"
        
        return True, "验证通过"
    
    def check_atom_conservation(self, reaction_smiles: str) -> Tuple[bool, Dict]:
        """
        检查原子守恒
        
        Returns:
            (是否守恒, 详细信息)
        """
        try:
            reactants, products = reaction_smiles.split('>>')
            
            reactant_mols = [Chem.MolFromSmiles(smi) for smi in reactants.split('.') if smi.strip()]
            product_mols = [Chem.MolFromSmiles(smi) for smi in products.split('.') if smi.strip()]
            
            reactant_atoms = Counter()
            for mol in reactant_mols:
                if mol:
                    for atom in mol.GetAtoms():
                        reactant_atoms[atom.GetSymbol()] += 1
            
            product_atoms = Counter()
            for mol in product_mols:
                if mol:
                    for atom in mol.GetAtoms():
                        product_atoms[atom.GetSymbol()] += 1
            
            # 比较原子数量
            is_conserved = True
            diff = {}
            all_atoms = set(reactant_atoms.keys()) | set(product_atoms.keys())
            
            for atom in all_atoms:
                r_count = reactant_atoms.get(atom, 0)
                p_count = product_atoms.get(atom, 0)
                if r_count != p_count:
                    is_conserved = False
                    diff[atom] = {'reactants': r_count, 'products': p_count, 'diff': r_count - p_count}
            
            return is_conserved, {
                'is_conserved': is_conserved,
                'reactant_atoms': dict(reactant_atoms),
                'product_atoms': dict(product_atoms),
                'difference': diff
            }
        except Exception as e:
            return False, {'error': str(e)}
    
    def map_reaction(self, reaction_smiles: str, verbose: bool = True) -> Dict:
        """
        对反应进行原子映射
        
        Args:
            reaction_smiles: 反应 SMILES，格式: "反应物1.反应物2>>产物1.产物2"
            verbose: 是否打印详细信息
        
        Returns:
            {
                'success': bool,
                'input_smiles': str,
                'mapped_smiles': str,  # 带原子编号的映射结果
                'confidence': float,
                'missing_atoms': int,
                'atom_conservation': dict,
                'error': str
            }
        """
        result = {
            'success': False,
            'input_smiles': reaction_smiles,
            'mapped_smiles': '',
            'confidence': 0.0,
            'missing_atoms': -1,
            'atom_conservation': {},
            'error': ''
        }
        
        # 1. 验证格式
        is_valid, msg = self.validate_reaction_smiles(reaction_smiles)
        if not is_valid:
            result['error'] = msg
            if verbose:
                print(f"❌ 验证失败: {msg}")
            return result
        
        # 2. 规范化 SMILES
        reactants, products = reaction_smiles.split('>>')
        clean_reactants = []
        clean_products = []
        
        for smi in reactants.split('.'):
            cleaned = self.clean_smiles(smi.strip())
            if cleaned:
                clean_reactants.append(cleaned)
        
        for smi in products.split('.'):
            cleaned = self.clean_smiles(smi.strip())
            if cleaned:
                clean_products.append(cleaned)
        
        clean_rxn = f"{'.'.join(clean_reactants)}>>{'.'.join(clean_products)}"
        
        # 3. 检查原子守恒
        is_conserved, conservation_info = self.check_atom_conservation(clean_rxn)
        result['atom_conservation'] = conservation_info
        
        if verbose and not is_conserved:
            print(f"⚠️  原子不守恒（可能有离去基团或其他试剂参与）")
        
        # 4. 进行原子映射
        try:
            mapped_result = next(self._mapper.map_reactions_with_info([clean_rxn]))
            mapped_rxn = mapped_result['mapped_rxn']
            confidence = mapped_result['confidence']
            
            # 计算缺失原子数
            r_maps = set(re.findall(r':(\d+)', mapped_rxn.split('>>')[0]))
            p_maps = set(re.findall(r':(\d+)', mapped_rxn.split('>>')[1]))
            missing_atoms = len(p_maps - r_maps)
            
            result['mapped_smiles'] = mapped_rxn
            result['confidence'] = float(confidence)
            result['missing_atoms'] = missing_atoms
            result['success'] = True
            
            if verbose:
                print(f"\n{'='*60}")
                print(f"🔬 原子映射结果")
                print(f"{'='*60}")
                print(f"输入: {reaction_smiles}")
                print(f"映射: {mapped_rxn}")
                print(f"置信度: {confidence:.4f}")
                print(f"缺失原子: {missing_atoms}")
                print(f"{'='*60}\n")
        
        except Exception as e:
            result['error'] = f"映射失败: {str(e)}"
            if verbose:
                print(f"❌ 映射失败: {str(e)}")
        
        return result
    
    def map_reactions_batch(self, reaction_list: List[str], verbose: bool = False) -> List[Dict]:
        """批量映射反应"""
        results = []
        for i, rxn in enumerate(reaction_list):
            if verbose:
                print(f"处理 {i+1}/{len(reaction_list)}: {rxn[:50]}...")
            result = self.map_reaction(rxn, verbose=False)
            results.append(result)
        return results


# 便捷函数
_mapper_instance = None

def get_mapper(batch_size: int = 10) -> ReactionMapper:
    """获取映射器实例"""
    global _mapper_instance
    if _mapper_instance is None:
        _mapper_instance = ReactionMapper(batch_size=batch_size)
    return _mapper_instance

def map_reaction(reaction_smiles: str, verbose: bool = True) -> Dict:
    """
    快速映射单个反应
    
    Args:
        reaction_smiles: 反应 SMILES，格式: "反应物>>产物"
    
    Returns:
        映射结果字典
    
    Example:
        >>> result = map_reaction("CC=CC.C=C>>CCCC=C")
        >>> print(result['mapped_smiles'])
    """
    mapper = get_mapper()
    return mapper.map_reaction(reaction_smiles, verbose=verbose)

def map_reactions(reaction_list: List[str]) -> List[Dict]:
    """
    批量映射反应
    
    Args:
        reaction_list: 反应 SMILES 列表
    
    Returns:
        映射结果列表
    """
    mapper = get_mapper()
    return mapper.map_reactions_batch(reaction_list)


def interactive_mode():
    """交互式模式"""
    print("\n" + "="*60)
    print("🧪 反应原子映射工具 - 交互式模式")
    print("="*60)
    print("输入反应 SMILES 进行原子映射")
    print("格式: 反应物1.反应物2>>产物1.产物2")
    print("输入 'q' 或 'quit' 退出")
    print("="*60 + "\n")
    
    mapper = get_mapper()
    
    while True:
        try:
            rxn = input("请输入反应 SMILES: ").strip()
            
            if rxn.lower() in ['q', 'quit', 'exit']:
                print("👋 再见！")
                break
            
            if not rxn:
                continue
            
            mapper.map_reaction(rxn, verbose=True)
            
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='反应原子映射工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python rxn_atom_mapper.py "CC=CC>>CC(C)C"
  python rxn_atom_mapper.py --interactive
  python rxn_atom_mapper.py --file reactions.txt
        """
    )
    parser.add_argument('reaction', nargs='?', type=str, default=None,
                        help='反应 SMILES（格式: 反应物>>产物）')
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='交互式模式')
    parser.add_argument('--file', '-f', type=str, default=None,
                        help='从文件读取反应（每行一个反应）')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出文件路径')
    parser.add_argument('--batch-size', type=int, default=10,
                        help='批处理大小（默认: 10）')
    
    args = parser.parse_args()
    
    # 交互式模式
    if args.interactive:
        interactive_mode()
        return
    
    # 从文件读取
    if args.file:
        import json
        from pathlib import Path
        
        input_file = Path(args.file)
        if not input_file.exists():
            print(f"❌ 文件不存在: {input_file}")
            return
        
        with open(input_file, 'r', encoding='utf-8') as f:
            reactions = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        
        print(f"📂 从文件读取 {len(reactions)} 个反应")
        
        mapper = get_mapper(batch_size=args.batch_size)
        results = mapper.map_reactions_batch(reactions, verbose=True)
        
        # 统计
        success = sum(1 for r in results if r['success'])
        print(f"\n✅ 成功: {success}/{len(results)}")
        
        # 保存结果
        if args.output:
            output_file = Path(args.output)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"💾 结果已保存到: {output_file}")
        
        return
    
    # 单个反应
    if args.reaction:
        result = map_reaction(args.reaction)
        
        if args.output:
            import json
            from pathlib import Path
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"💾 结果已保存到: {args.output}")
        
        return
    
    # 没有输入，显示帮助
    parser.print_help()


if __name__ == "__main__":
    main()


