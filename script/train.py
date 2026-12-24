
import os
import sys
import json
import logging
import argparse
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from typing import Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import BalancedTrainingDataset
from best_model.esm_model import LaccaseModel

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
    parser = argparse.ArgumentParser(description="Laccase ESM Fine-tuning with Logging")
    parser.add_argument('--train_pos', type=str, required=True)
    parser.add_argument('--train_neg', type=str, required=True)
    parser.add_argument('--val_pos', type=str, required=True)
    parser.add_argument('--val_neg', type=str, required=True)
    parser.add_argument('--test_pos', type=str, required=True)
    parser.add_argument('--test_neg', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True, help="本地 ESM 模型路径")
    parser.add_argument('--output_dim', type=int, default=2, help="任务类别数（如二分类设2，三分类设3）")
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--last_layers', type=int, default=1, help="解冻 ESM 最后 N 层")
    parser.add_argument('--num_blocks', type=int, default=2, help="ELA 模块数")
    parser.add_argument('--save_path', type=str, default="./checkpoints")
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--accum_steps', type=int, default=2)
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


# ------------------------- 数据加载 -------------------------
def get_loaders(args, mode: str):
    if mode == 'train':
        pos_path, neg_path = args.train_pos, args.train_neg
        dynamic = True
    elif mode == 'val':
        pos_path, neg_path = args.val_pos, args.val_neg
        dynamic = False
    elif mode == 'test':
        pos_path, neg_path = args.test_pos, args.test_neg
        dynamic = False
    else:
        raise ValueError("mode must be 'train', 'val', or 'test'")

    dataset = BalancedTrainingDataset(
        positive_path=pos_path,
        negative_path=neg_path,
        dynamic_negative_sampling=dynamic
    )

    num_workers = min(4, (os.cpu_count() or 2) // 2)
    if args.batch_size <= 2:
        num_workers = 0

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(mode == 'train'),
        collate_fn=BalancedTrainingDataset.collate_fn,
        num_workers=num_workers,
        prefetch_factor=2 if (mode == 'train' and num_workers > 0) else 1,
        pin_memory=True,
        persistent_workers=(mode == 'train' and num_workers > 0)
    )


# ------------------------- 评估函数（支持详细分类报告） -------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, str]:
    model.eval()
    all_preds = []
    all_labels = []
    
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
    report = classification_report(all_labels, all_preds, zero_division=0, digits=4)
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
        output_dim=args.output_dim  # 适配动态类别数
    )

    # 启用梯度检查点
    if hasattr(model, "model_esm"):
        if hasattr(model.model_esm, "gradient_checkpointing_enable"):
            model.model_esm.gradient_checkpointing_enable()
            logging.info("Gradient checkpointing enabled via gradient_checkpointing_enable()")
        elif hasattr(model.model_esm, "set_grad_checkpointing"):
            try:
                model.model_esm.set_grad_checkpointing(True)
                logging.info("Gradient checkpointing enabled via set_grad_checkpointing(True)")
            except Exception:
                pass

    model = model.to(device)

    # ------------------- 兼容性修补：_get_last_layer_idx -------------------
    class _CallableInt(int):
        def __call__(self):
            return int(self)

    if hasattr(model, "_get_last_layer_idx"):
        orig = model._get_last_layer_idx
        last_idx_val = orig() if callable(orig) else int(orig)
        model._get_last_layer_idx = _CallableInt(last_idx_val)

    # ------------------- 解冻策略 -------------------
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
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    # ------------------- 训练循环 -------------------
    best_acc = 0.0
    patience_counter = 0
    history = []

    logging.info("===== 开始模型训练 =====")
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

        # ------------------- 验证 -------------------
        avg_loss = total_loss / max(1, len(train_loader))
        val_acc, val_report = evaluate(model, val_loader, device)
        current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else args.lr
        
        logging.info(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.2e}")
        
        # 记录历史
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'val_acc': val_acc,
            'lr': current_lr
        })

        # 保存最佳模型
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

    # 保存训练历史 JSON
    history_path = os.path.join(args.save_path, "training_history.json")
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)
    logging.info(f"训练指标历史已保存至: {history_path}")

    # ------------------- 测试评估 -------------------
    best_ckpt_path = os.path.join(args.save_path, "best_model.pth")
    if not os.path.exists(best_ckpt_path):
        logging.warning("未找到保存的最佳模型权重，跳过测试步骤。")
        return

    logging.info("===== 加载最佳模型进行最终测试集评估 =====")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    
    test_acc, test_report = evaluate(model, test_loader, device)
    logging.info(f"最终测试集准确率 (Test Accuracy): {test_acc:.4f}")
    logging.info(f"测试集详细分类报告:\n{test_report}")

    final_path = os.path.join(args.save_path, "final_model.pth")
    torch.save(model.state_dict(), final_path)
    logging.info(f"最终完整模型权重已保存至: {final_path}")


# ------------------------- 入口 -------------------------
if __name__ == "__main__":
    args = parse_args()
    train(args)