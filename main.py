"""
=============================================================================
Electrosynth-GAT-Predictor (Ultimate Edition) - v2.1
电化学合成产率预测系统 - 主运行脚本
=============================================================================

更新日志 (2026-01-15):
- 添加自动备份功能，每次训练前备份旧数据
- 添加版本管理，支持查看和恢复历史版本
- 每次完整训练流程自动清除缓存，重新生成数据

更新日志 (2026-01-14):
- 支持260114目录下的多JSON文件数据
- 整合reagent/solvent/catalyst/electrolyte的分子全局特征
- 使用Spearman相关系数作为早停指标
- 支持3或4核心原子的反应

使用方法:
    python main.py --full          # 完整流程(自动备份+重新处理)
    python main.py --process       # 仅数据处理(需加--force-reload)
    python main.py --train         # 仅训练
    python main.py --inference     # 推理
    python main.py --list-backups  # 查看备份列表
    python main.py --restore <文件名>  # 恢复指定备份
"""

import os
import sys
import argparse
import json
import logging
import shutil
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.module1_graph_construction import build_dataset_from_json
from src.module2_dataset import (
    create_dataset, 
    get_data_stats,
    list_backups,
    restore_backup,
    backup_existing_files,
    get_data_source_name,
    get_timestamp
)
from src.module3_gat_model import (
    ElectrosynthGAT, 
    TrainingConfig, 
    run_cross_validation,
    plot_training_curves
)
from src.module4_inference import (
    ReactionConditionPredictor,
    ConditionGenerator,
    predict_reaction_conditions,
    format_results_table
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ProjectConfig:
    """项目配置"""
    ROOT_DIR = Path(__file__).parent
    DATA_DIR = ROOT_DIR / 'data'
    PROCESSED_DIR = ROOT_DIR / 'processed'
    MODELS_DIR = ROOT_DIR / 'models'
    LOGS_DIR = ROOT_DIR / 'logs'
    BACKUPS_DIR = ROOT_DIR / 'processed' / 'backups'
    MODEL_BACKUPS_DIR = ROOT_DIR / 'models' / 'backups'
    
    # 数据目录 (使用筛选后的有效数据)
    JSON_PATH = DATA_DIR / '260115_filtered_2'
    
    MODEL_PATH = MODELS_DIR / 'best_gat_model.pt'
    VOCAB_PATH = PROCESSED_DIR / 'vocab.pkl'
    
    # 训练参数
    NUM_EPOCHS = 150
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    NUM_FOLDS = 5
    EARLY_STOPPING_PATIENCE = 20
    EARLY_STOPPING_METRIC = 'spearman'  # 使用Spearman作为早停指标
    
    @classmethod
    def ensure_dirs(cls):
        for dir_path in [cls.PROCESSED_DIR, cls.MODELS_DIR, cls.LOGS_DIR, 
                         cls.BACKUPS_DIR, cls.MODEL_BACKUPS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_data_source(cls) -> str:
        """获取当前数据源名称"""
        return get_data_source_name(str(cls.JSON_PATH))


def backup_models(config: ProjectConfig = None):
    """备份现有模型文件"""
    if config is None:
        config = ProjectConfig
    
    config.ensure_dirs()
    
    # 需要备份的模型文件
    model_files = list(config.MODELS_DIR.glob('*.pt'))
    
    if not model_files:
        return []
    
    timestamp = get_timestamp()
    backed_up = []
    
    for model_path in model_files:
        if model_path.parent.name == 'backups':
            continue  # 跳过备份目录中的文件
        
        # 获取文件修改时间
        mtime = model_path.stat().st_mtime
        mtime_str = datetime.fromtimestamp(mtime).strftime("%Y%m%d_%H%M%S")
        
        # 新文件名
        backup_name = f"{model_path.stem}_{mtime_str}{model_path.suffix}"
        backup_path = config.MODEL_BACKUPS_DIR / backup_name
        
        if not backup_path.exists():
            shutil.copy2(model_path, backup_path)
            backed_up.append(backup_name)
            logger.info(f"已备份模型: {model_path.name} -> backups/{backup_name}")
    
    return backed_up


def show_backups():
    """显示所有备份文件"""
    config = ProjectConfig
    config.ensure_dirs()
    
    print("\n" + "=" * 70)
    print("📦 备份文件列表")
    print("=" * 70)
    
    # 数据备份
    print("\n📊 数据备份 (processed/backups/):")
    print("-" * 50)
    data_backups = list_backups(str(config.PROCESSED_DIR))
    if data_backups:
        for backup in data_backups:
            print(f"  {backup['filename']:<45} {backup['size_mb']:.1f}MB  {backup['modified']}")
    else:
        print("  (无备份)")
    
    # 模型备份
    print("\n🧠 模型备份 (models/backups/):")
    print("-" * 50)
    if config.MODEL_BACKUPS_DIR.exists():
        model_backups = sorted(config.MODEL_BACKUPS_DIR.glob('*.pt'), 
                               key=lambda x: x.stat().st_mtime, reverse=True)
        if model_backups:
            for backup_path in model_backups:
                stat = backup_path.stat()
                size_mb = stat.st_size / (1024 * 1024)
                modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                print(f"  {backup_path.name:<45} {size_mb:.1f}MB  {modified}")
        else:
            print("  (无备份)")
    else:
        print("  (无备份)")
    
    print("\n" + "=" * 70)


def restore_data_backup(backup_filename: str):
    """恢复数据备份"""
    config = ProjectConfig
    
    print(f"\n正在恢复: {backup_filename}")
    
    success = restore_backup(str(config.PROCESSED_DIR), backup_filename)
    
    if success:
        print(f"✅ 已恢复: {backup_filename}")
    else:
        print(f"❌ 恢复失败: {backup_filename}")


def process_data(force_reload: bool = False, auto_backup: bool = True):
    """数据处理"""
    print("\n" + "=" * 70)
    print("🔧 Step 1: 数据处理与图构建 (v2.1)")
    print("=" * 70)
    
    config = ProjectConfig
    config.ensure_dirs()
    
    if not config.JSON_PATH.exists():
        print(f"❌ 错误: 数据路径不存在 {config.JSON_PATH}")
        return None
    
    data_source = config.get_data_source()
    timestamp = get_timestamp()
    
    print(f"📂 数据目录: {config.JSON_PATH}")
    print(f"📁 输出目录: {config.PROCESSED_DIR}")
    print(f"🏷️  数据源: {data_source}")
    print(f"⏰ 时间戳: {timestamp}")
    
    if force_reload and auto_backup:
        print("\n📦 正在备份现有数据...")
    
    print("\n开始处理...")
    dataset = create_dataset(
        root=str(config.ROOT_DIR),
        json_path=str(config.JSON_PATH),
        force_reload=force_reload,
        auto_backup=auto_backup
    )
    
    stats = get_data_stats(dataset)
    
    print("\n" + "-" * 50)
    print("📊 数据集统计:")
    print("-" * 50)
    print(f"  样本总数: {stats['num_samples']}")
    print(f"  3核心原子样本: {stats['core_3_count']}")
    print(f"  4核心原子样本: {stats['core_4_count']}")
    print(f"  平均产率: {stats['yield_mean']*100:.1f}% ± {stats['yield_std']*100:.1f}%")
    print(f"  产率范围: [{stats['yield_min']*100:.1f}%, {stats['yield_max']*100:.1f}%]")
    print(f"  平均节点数: {stats['avg_nodes']:.1f}")
    
    print("\n📚 词典大小:")
    for name, size in stats['vocab_sizes'].items():
        print(f"  {name}: {size}")
    
    print("\n✅ 数据处理完成!")
    
    return dataset


def train_model(dataset=None, device=None, backup_models_first: bool = True):
    """模型训练"""
    print("\n" + "=" * 70)
    print("🧠 Step 2: GAT模型训练 (v2.1 - Spearman早停)")
    print("=" * 70)
    
    config = ProjectConfig
    config.ensure_dirs()
    
    # 备份现有模型
    if backup_models_first:
        print("\n📦 正在备份现有模型...")
        backed_up = backup_models(config)
        if backed_up:
            print(f"   已备份 {len(backed_up)} 个模型文件")
        else:
            print("   无需备份（无现有模型）")
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  计算设备: {device}")
    
    if dataset is None:
        print("📂 加载数据集...")
        dataset = create_dataset(
            root=str(config.ROOT_DIR),
            json_path=str(config.JSON_PATH),
            force_reload=False,
            auto_backup=False  # 仅训练时不需要备份数据
        )
    
    print(f"   样本数: {len(dataset)}")
    
    vocab_sizes = dataset.vocab.get_vocab_sizes()
    
    train_config = TrainingConfig(
        num_epochs=config.NUM_EPOCHS,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        num_folds=config.NUM_FOLDS,
        early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
        early_stopping_metric=config.EARLY_STOPPING_METRIC,
        save_dir=str(config.MODELS_DIR),
        log_dir=str(config.LOGS_DIR)
    )
    
    print("\n📋 训练配置:")
    print(f"   Epochs: {train_config.num_epochs}")
    print(f"   Batch Size: {train_config.batch_size}")
    print(f"   Learning Rate: {train_config.learning_rate}")
    print(f"   K-Folds: {train_config.num_folds}")
    print(f"   Early Stop Metric: {train_config.early_stopping_metric}")
    print(f"   Early Stop Patience: {train_config.early_stopping_patience}")
    
    print("\n" + "-" * 50)
    print("开始训练...")
    print("-" * 50)
    
    results = run_cross_validation(dataset, vocab_sizes, train_config, device)
    
    summary = results['summary']
    print("\n" + "=" * 50)
    print("📈 5-Fold 交叉验证结果:")
    print("=" * 50)
    print(f"  MAE:      {summary['mae_mean']*100:.2f}% ± {summary['mae_std']*100:.2f}%")
    print(f"  RMSE:     {summary['rmse_mean']*100:.2f}% ± {summary['rmse_std']*100:.2f}%")
    print(f"  R²:       {summary['r2_mean']:.4f} ± {summary['r2_std']:.4f}")
    print(f"  Pearson:  {summary['pearson_mean']:.4f} ± {summary['pearson_std']:.4f}")
    print(f"  Spearman: {summary['spearman_mean']:.4f} ± {summary['spearman_std']:.4f}")
    print(f"\n  最佳折: Fold {results['best_fold']}")
    
    curves_path = config.LOGS_DIR / 'training_curves.png'
    plot_training_curves(results['fold_results'], save_path=str(curves_path))
    print(f"\n📊 训练曲线已保存: {curves_path}")
    
    print("\n✅ 训练完成!")
    
    return results


def run_inference(
    reactant_smiles: str,
    product_smiles: str,
    num_conditions: int = 5000,
    top_k: int = 10
):
    """条件推理 (v3.0)"""
    print("\n" + "=" * 70)
    print("🔍 Step 3: 反应条件推理 (v3.0)")
    print("=" * 70)
    
    config = ProjectConfig
    
    if not config.MODEL_PATH.exists():
        print(f"❌ 模型不存在: {config.MODEL_PATH}")
        return None
    
    if not config.VOCAB_PATH.exists():
        print(f"❌ 词典不存在: {config.VOCAB_PATH}")
        return None
    
    print(f"🧪 反应物: {reactant_smiles}")
    print(f"🎯 产物: {product_smiles}")
    
    results = predict_reaction_conditions(
        reactant_smiles=reactant_smiles,
        product_smiles=product_smiles,
        model_path=str(config.MODEL_PATH),
        vocab_path=str(config.VOCAB_PATH),
        num_conditions=num_conditions,
        top_k=top_k,
        log_dir=str(config.LOGS_DIR)
    )
    
    if results:
        print("\n" + format_results_table(results))
    
    return results


def run_full_pipeline(force_reload: bool = True):
    """
    完整流程
    
    Args:
        force_reload: 是否强制重新处理数据（默认True，每次训练都重新生成）
    """
    print("\n" + "=" * 70)
    print("🚀 Electrosynth-GAT-Predictor 完整流程 (v2.1)")
    print("=" * 70)
    
    config = ProjectConfig
    print(f"\n🏷️  数据源: {config.get_data_source()}")
    print(f"⏰ 时间戳: {get_timestamp()}")
    
    # 完整流程默认强制重新处理数据
    dataset = process_data(force_reload=force_reload, auto_backup=True)
    if dataset is None:
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_model(dataset, device, backup_models_first=True)
    
    print("\n" + "=" * 70)
    print("🎉 完整流程执行完毕!")
    print("=" * 70)
    print("\n💡 提示: 使用 --list-backups 查看所有历史版本")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Electrosynth-GAT-Predictor v2.1 - 电化学合成产率预测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --full                    # 完整流程(自动备份+重新处理)
  python main.py --full --no-force-reload  # 完整流程(使用缓存数据)
  python main.py --process --force-reload  # 重新处理数据
  python main.py --train                   # 仅训练
  python main.py --list-backups            # 查看备份列表
  python main.py --restore vocab_20260115_123456.pkl  # 恢复备份
        """
    )
    
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--full', action='store_true', 
                           help='完整流程(默认自动备份+重新处理数据)')
    mode_group.add_argument('--process', action='store_true', 
                           help='仅数据处理(需加--force-reload)')
    mode_group.add_argument('--train', action='store_true', 
                           help='仅训练(使用现有数据)')
    mode_group.add_argument('--inference', action='store_true', 
                           help='推理')
    mode_group.add_argument('--list-backups', action='store_true', 
                           help='查看所有备份文件')
    mode_group.add_argument('--restore', type=str, metavar='FILE',
                           help='恢复指定的备份文件')
    
    parser.add_argument('--smiles', type=str, help='产物SMILES (--inference 模式)')
    parser.add_argument('--reactants', type=str, help='反应物SMILES，多个用.分隔 (--inference 模式)')
    parser.add_argument('--force-reload', action='store_true', 
                       help='强制重新处理数据')
    parser.add_argument('--no-force-reload', action='store_true',
                       help='不强制重新处理(用于--full时使用缓存)')
    parser.add_argument('--no-backup', action='store_true',
                       help='不自动备份')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("   ⚡ Electrosynth-GAT-Predictor (v2.1)")
    print("   🧪 电化学合成产率预测系统")
    print("=" * 70)
    print(f"   时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   CUDA: {'可用 ✓' if torch.cuda.is_available() else '不可用 ✗'}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)
    
    # 处理备份相关命令
    if args.list_backups:
        show_backups()
        return
    
    if args.restore:
        restore_data_backup(args.restore)
        return
    
    # 更新配置
    if args.epochs:
        ProjectConfig.NUM_EPOCHS = args.epochs
    if args.batch_size:
        ProjectConfig.BATCH_SIZE = args.batch_size
    if args.lr:
        ProjectConfig.LEARNING_RATE = args.lr
    
    auto_backup = not args.no_backup
    
    if args.full:
        # 完整流程默认force_reload=True，除非指定--no-force-reload
        force_reload = not args.no_force_reload
        run_full_pipeline(force_reload=force_reload)
    elif args.process:
        process_data(force_reload=args.force_reload, auto_backup=auto_backup)
    elif args.train:
        train_model(backup_models_first=auto_backup)
    elif args.inference:
        if not args.smiles or not args.reactants:
            print("❌ 需要 --smiles (产物) 和 --reactants (反应物) 参数")
            print("   示例: python main.py --inference --reactants 'C=CC.C=C' --smiles 'CCCC'")
            return
        run_inference(args.reactants, args.smiles)
    else:
        print("\n请选择运行模式:")
        print("  --full          完整流程(自动备份+重新处理)")
        print("  --process       仅数据处理")
        print("  --train         仅训练")
        print("  --inference     推理")
        print("  --list-backups  查看备份列表")
        print("  --restore FILE  恢复备份文件")
        print("\n使用 -h 查看详细帮助")


if __name__ == "__main__":
    main()
