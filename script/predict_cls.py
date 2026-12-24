#!/usr/bin/env python
import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast
from tqdm import tqdm
import argparse
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ==================================================
# 导入本地模块
# ==================================================
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from best_model.esm_model import LaccaseModel  # 确保与项目使用的模型类一致
from dataset.fasta_dataset import FastaDataset


# ==================================================
# 参数解析
# ==================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Protein Classification Inference -> CSV")
    parser.add_argument('--model_path', type=str, required=True,
                        help="ESM 预训练权重，如 esm1b_t33_650M_UR50S.pt")
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help="训练好的模型权重，如 ckpt/best_model.pth")
    parser.add_argument('--inference_data', type=str, required=True,
                        help="待预测的 FASTA 文件")
    parser.add_argument('--output_csv', type=str, required=True,
                        help="输出 CSV 文件路径（如 results/predictions.csv）")
    parser.add_argument('--output_dim', type=int, default=3, choices=[2, 3],
                        help="分类任务维度: 2 = 二分类(非MCOs/MCOs), 3 = 三分类(普通/耐热/耐盐)")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--prob_threshold', type=float, default=0.5,
                        help="分类概率阈值（适用于二分类或多标签判定）")
    parser.add_argument('--use_compile', action='store_true',
                        help="使用 torch.compile 加速推理")
    return parser.parse_args()


# ==================================================
# 主函数
# ==================================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Target Task Mode: {args.output_dim}-Class Classification")

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    # ------------------- 类别名称映射 -------------------
    if args.output_dim == 2:
        CLASS_NAMES = ["non_mco", "mco"]
    elif args.output_dim == 3:
        CLASS_NAMES = ["ordinary", "thermophilic", "halophilic"]
    else:
        raise ValueError("output_dim 必须为 2 或 3！")

    # ------------------- 加载模型 -------------------
    print("Loading model...")
    model = LaccaseModel.from_pretrained(
        pretrained_model_path=args.model_path,
        output_dim=args.output_dim,
        freeze_esm=True,
        num_blocks=1,
        use_cls_token=True
    )
    
    # 兼容加载 checkpoint
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).float()
    model.eval()

    if args.use_compile and hasattr(torch, "compile"):
        print("Compiling model with torch.compile()...")
        model = torch.compile(model, mode="reduce-overhead", fullgraph=True)

    # ------------------- 加载数据 -------------------
    print("Loading dataset...")
    dataset = FastaDataset(args.inference_data, label=None)
    if len(dataset) == 0:
        print("Error: Empty dataset or all sequences exceed max length!")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=0,  # 设为 0 避免多进程编码崩溃
        pin_memory=True
    )

    # ------------------- 推理 -------------------
    all_results = []
    print(f"Starting inference on {len(dataset)} sequences...")
    progress = tqdm(dataloader, desc="Predict", total=len(dataloader))

    with torch.no_grad():
        for batch in progress:
            # 兼容 dataset 返回格式 (id, seq) 或 ((id, seq), label)
            names, sequences = [], []
            for item in batch:
                if isinstance(item[0], tuple):
                    names.append(item[0][0])
                    sequences.append(item[0][1])
                else:
                    names.append(item[0])
                    sequences.append(item[1])

            # 构造输入
            _, _, tokens = model.converter(list(zip(names, sequences)))
            tokens = tokens.to(device, non_blocking=True)

            with autocast(device_type='cuda' if device.type == 'cuda' else 'cpu'):
                outputs = model(list(zip(names, sequences)), use_amp=True)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs  # (B, output_dim)

            # 根据分类维度选择激活函数
            if args.output_dim == 2:
                # 二分类：使用 Softmax 或 Sigmoid 均可，这里取 Softmax 概率
                probs = torch.softmax(logits, dim=-1)
                preds = probs.argmax(dim=-1).cpu().numpy()
            else:
                # 三分类：采用 Softmax 获得互斥类别概率，或使用 Sigmoid 处理多标签
                # 这里根据项目需求采用 Softmax 互斥预测主类别，同时输出各类的归一化概率
                probs = torch.softmax(logits, dim=-1)
                preds = probs.argmax(dim=-1).cpu().numpy()

            probs_np = probs.cpu().numpy()

            # 结果收集
            for i in range(len(names)):
                row = {
                    "id": names[i],
                    "sequence": sequences[i],
                    "predicted_class_idx": int(preds[i]),
                    "predicted_class_name": CLASS_NAMES[preds[i]]
                }
                # 记录每个类别的预测概率
                for j, cname in enumerate(CLASS_NAMES):
                    row[f"{cname}_prob"] = f"{probs_np[i, j]:.4f}"
                
                all_results.append(row)

    # ------------------- 保存 CSV -------------------
    df = pd.DataFrame(all_results)
    df.to_csv(args.output_csv, index=False)
    print(f"\nPrediction completed! Saved {len(df)} results -> {args.output_csv}")

    # ------------------- 统计信息 -------------------
    print("\n=== Prediction Summary ===")
    for cname in CLASS_NAMES:
        count = (df["predicted_class_name"] == cname).sum()
        print(f"Class '{cname}': {count} sequences")


if __name__ == "__main__":
    main()