import os
import sys
import json
import logging
import argparse
from datetime import datetime
import torch
import torch.nn as nn
from typing import Tuple
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

# 添加项目根目录
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from best_model.esm_model import LaccaseModel
from dataset.multitasking_dataset import SemiSupervisedTernaryDataset
from interpret_utils import extract_and_save_interpretability


# ------------------------- 日志配置函数 -------------------------
def setup_logging(save_path: str):
    os.makedirs(save_path, exist_ok=True)
    log_file = os.path.join(save_path, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logging.info(f"日志将同时输出到终端和文件: {log_file}")


# ------------------------- 参数解析 -------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Laccase 3-Class ESM Fine-tuning")
    
    parser.add_argument('--train_pos1', type=str, required=True, help="嗜热训练集 (Thermo, Label 1)")
    parser.add_argument('--train_pos2', type=str, required=True, help="嗜盐训练集 (Halo, Label 2)")
    parser.add_argument('--val_pos1', type=str, required=True)
    parser.add_argument('--val_pos2', type=str, required=True)
    parser.add_argument('--test_pos1', type=str, required=True)
    parser.add_argument('--test_pos2', type=str, required=True)
    
#    parser.add_argument('--val_neg', type=str, required=True)
#    parser.add_argument('--test_neg', type=str, required=True)
    parser.add_argument('--unlabeled', type=str, required=True, help="普通蛋白/无标签数据集 (Unlabeled, Label 0)")
    
    parser.add_argument('--model_path', type=str, required=True, help="本地 ESM 模型路径")
    parser.add_argument('--output_dim', type=int, default=3, help="三分类设为 3")
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--last_layers', type=int, default=2, help="解冻 ESM 最后 N 层")
    parser.add_argument('--num_blocks', type=int, default=1, help="ELA 模块数")
    parser.add_argument('--save_path', type=str, default="./ckpt/cls")
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--accum_steps', type=int, default=4)
    parser.add_argument('--use_cls_token', action='store_true', default=True)
    parser.add_argument('--cls_weight', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


# ------------------------- 随机种子 -------------------------
def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------------- 数据加载函数 -------------------------
def get_loaders(args, mode: str):
    if mode == 'train':
        unlabeled_path = args.unlabeled
        thermo_path = args.train_pos1
        halo_path = args.train_pos2
    elif mode == 'val':
        unlabeled_path = None
        thermo_path = args.val_pos1
        halo_path = args.val_pos2
    elif mode == 'test':
        unlabeled_path = None
        thermo_path = args.test_pos1
        halo_path = args.test_pos2
    else:
        raise ValueError("mode must be 'train', 'val', or 'test'")

    dataset = SemiSupervisedTernaryDataset(
        unlabeled_path=unlabeled_path,
        thermo_path=thermo_path,
        halo_path=halo_path,
        max_per_class=10000  # 限制每个类别最多使用 10,000 条数据，大幅减少训练轮次
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(mode == 'train'),
        collate_fn=SemiSupervisedTernaryDataset.collate_fn,
        num_workers=0,  # 设为 0 避免多进程编码报错
        pin_memory=True
    )


# ------------------------- 评估函数 -------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, str]:
    model.eval()
    all_preds = []
    all_labels = []
    
    # 直接解包由 collate_fn 返回的 (sequences, labels)
    for sequences, labels in loader:
        labels = labels.to(device, non_blocking=True)
        
        with autocast(device_type='cuda', enabled=(device.type == 'cuda')):
            outputs = model(sequences, use_amp=True)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    if len(all_labels) == 0:
        return 0.0, "Empty loader"

    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4, zero_division=0)
    return acc, report


# ------------------------- 解冻最后 N 层 -------------------------
def unfreeze_last_layers(model, n_layers: int):
    if not hasattr(model, "_get_last_layer_idx"):
        raise AttributeError("_get_last_layer_idx not found in model")
    last_idx = model._get_last_layer_idx() if callable(model._get_last_layer_idx) else int(model._get_last_layer_idx)
    start_idx = max(0, last_idx - n_layers + 1)
    return list(range(start_idx, last_idx + 1))


# ------------------------- 主训练函数 -------------------------
def train(args):
    set_seed(args.seed)
    setup_logging(args.save_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    logging.info(f"Training Arguments: {json.dumps(vars(args), indent=2, ensure_ascii=False)}")

    # ------------------- 模型加载 -------------------
    model = LaccaseModel.from_pretrained(
        pretrained_model_path=args.model_path,
        num_blocks=args.num_blocks,
        freeze_esm=False,
        use_cls_token=args.use_cls_token,
        cls_weight=args.cls_weight,
        output_dim=args.output_dim  # 传入 3 适配三分类
    )

    if hasattr(model, "model_esm"):
        if hasattr(model.model_esm, "gradient_checkpointing_enable"):
            model.model_esm.gradient_checkpointing_enable()

    model = model.to(device)

    class _CallableInt(int):
        def __call__(self):
            return int(self)

    if hasattr(model, "_get_last_layer_idx"):
        orig = model._get_last_layer_idx
        last_idx_val = orig() if callable(orig) else int(orig)
        model._get_last_layer_idx = _CallableInt(last_idx_val)

    unfreeze_indices = unfreeze_last_layers(model, args.last_layers)
    logging.info(f"Unfreezing ESM layers: {unfreeze_indices}")

    for name, p in model.named_parameters():
        p.requires_grad = False
        if any(f"layers.{i}." in name for i in unfreeze_indices):
            p.requires_grad = True
        if "blocks" in name or "classifier" in name or "final_classifier" in name or "per_residue_classifier" in name:
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logging.info(f"Trainable Parameters: {trainable:,} / {total:,} ({trainable/total:.1%})")

    # ------------------- 数据加载 -------------------
    train_loader = get_loaders(args, 'train')
    val_loader   = get_loaders(args, 'val')
    test_loader  = get_loaders(args, 'test')

    # ------------------- 优化器 + 调度器 -------------------
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-2
    )

    total_steps = max(1, len(train_loader) * args.epochs // max(1, args.accum_steps))
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.01)
    
    # 忽略标签为 -100 的样本（SemiSupervisedTernaryDataset 中无标签数据默认赋予 -100 用于半监督掩码训练）
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    scaler = GradScaler()

    best_acc = 0.0
    patience_counter = 0
    history = []

    logging.info("===== 开始三分类半监督模型训练 =====")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for step, (sequences, labels) in enumerate(pbar):
            labels = labels.to(device, non_blocking=True)

            with autocast(device_type='cuda', enabled=(device.type == 'cuda')):
                outputs = model(sequences, use_amp=True)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                loss = criterion(logits, labels) / args.accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.accum_steps == 0 or step == len(train_loader) - 1:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * args.accum_steps
            current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else args.lr
            pbar.set_postfix({'loss': f'{loss.item() * args.accum_steps:.4f}', 'lr': f'{current_lr:.2e}'})

        avg_loss = total_loss / max(1, len(train_loader))
        val_acc, val_report = evaluate(model, val_loader, device)
        current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else args.lr
        
        logging.info(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.2e}")
        
        if (epoch + 1) % 5 == 0 or val_acc > best_acc:
            try:
                extract_and_save_interpretability(model, val_loader, device, args.save_path, epoch + 1)
            except Exception as e:
                logging.warning(f"可解释性特征提取失败: {str(e)}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'val_acc': val_acc,
            'lr': current_lr
        })

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            ckpt_path = os.path.join(args.save_path, "best_model.pth")
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc,
                'args': vars(args)
            }, ckpt_path)
            logging.info(f" 保存新的最佳模型 -> {ckpt_path} (验证集准确率: {val_acc:.4f})")
            logging.info(f"验证集详细分类报告:\n{val_report}")
        else:
            patience_counter += 1
            logging.info(f"验证集准确率未提升 (当前: {val_acc:.4f}, 历史最佳: {best_acc:.4f}) | 早停计数: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                logging.info(" 触发 Early Stopping 早停机制，终止训练。")
                break

    history_path = os.path.join(args.save_path, "training_history.json")
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    best_ckpt_path = os.path.join(args.save_path, "best_model.pth")
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        test_acc, test_report = evaluate(model, test_loader, device)
        logging.info(f"最终测试集准确率 (Test Accuracy): {test_acc:.4f}")
        logging.info(f"测试集详细分类报告:\n{test_report}")


if __name__ == "__main__":
    args = parse_args()
    train(args)