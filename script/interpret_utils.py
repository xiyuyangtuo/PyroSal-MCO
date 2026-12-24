# best_script/interpret_utils.py

import os
import csv
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# 设置字体防止中文乱码
if HAS_MATPLOTLIB:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False


def extract_and_save_interpretability(model, loader, device, save_dir: str, epoch: int):

    model.eval()
    interp_dir = Path(save_dir) / f"interpretability_epoch_{epoch}"
    interp_dir.mkdir(parents=True, exist_ok=True)
    
    all_local_attns = []
    all_representations = []
    all_preds = []
    all_labels = []

    # 用于保存 IG 分析的行数据
    residue_rows = []
    top_rows = []
    summary_rows = []

    logging.info(f" 开始执行 Epoch {epoch} 的全面可解释性特征提取与归因分析...")

    with torch.no_grad():
        for batch_idx, (sequences, labels) in enumerate(loader):
            labels = labels.to(device, non_blocking=True)
            
            # 调用模型，开启 return_attn=True 和 return_repr=True
            outputs, (local_attns, _), final_repr = model(
                sequences, 
                return_attn=True, 
                return_repr=True, 
                use_amp=True
            )
            
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_representations.append(final_repr.cpu().numpy())
            
            # 收集 ELA 模块的注意力权重 (B, C, L)
            block_attn = local_attns[0].cpu().numpy()
            all_local_attns.append(block_attn)

    # -------------------------------------------------------------
    # 1. 可视化 ELA1d 局部注意力权重热图
    # -------------------------------------------------------------
    if len(all_local_attns) > 0 and HAS_MATPLOTLIB:
        sample_attn = all_local_attns[0][0]  # 取第一个样本的通道权重 (C, L)
        mean_position_attn = sample_attn.mean(axis=0)
        
        plt.figure(figsize=(10, 4))
        plt.plot(mean_position_attn, color='b', linewidth=1.5)
        plt.title(f"Epoch {epoch} - ELA1d Local Attention Response per Residue")
        plt.xlabel("Residue Position")
        plt.ylabel("Attention Weight")
        plt.grid(True, linestyle='--', alpha=0.6)
        
        plot_path = interp_dir / f"ela_attention_profile.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

    # -------------------------------------------------------------
    # 2. 保存高维特征表示用于 UMAP / t-SNE 降维分析
    # -------------------------------------------------------------
    repr_array = np.concatenate(all_representations, axis=0)  # (N_samples, L, C)
    seq_embeddings = repr_array.mean(axis=1)                  # (N_samples, C)
    
    np.save(interp_dir / f"seq_embeddings.npy", seq_embeddings)
    np.save(interp_dir / f"labels.npy", np.array(all_labels))

    # -------------------------------------------------------------
    # 3. 针对验证集样本执行 Integrated Gradients (IG) 残基归因
    # -------------------------------------------------------------
    # 为了避免验证集过大导致耗时过长，这里对验证集前 N 条序列（例如最多 20 条）做细致的 IG 归因解释
    max_ig_samples = 20
    sample_count = 0

    for sequences, labels in loader:
        for name, seq in sequences:
            if sample_count >= max_ig_samples:
                break
            
            target_class = int(labels[sample_count % len(labels)].item()) if len(labels) > 0 else 1
            
            try:
                attrs, score_input, score_base, comp_delta = integrated_gradients(
                    model, seq, name, target_class=target_class, steps=16
                )
                abs_attrs = np.abs(attrs)
                
                summary_rows.append({
                    'sequence_id': name,
                    'sequence_length': len(seq),
                    'explained_class': target_class,
                    'explained_logit': float(score_input),
                    'baseline_logit': float(score_base),
                    'sum_attributions': float(attrs.sum()),
                    'ig_completeness_delta': float(comp_delta),
                    'mean_abs_attribution': float(abs_attrs.mean()),
                    'max_abs_attribution': float(abs_attrs.max()),
                })
                
                for i, (aa, value) in enumerate(zip(seq, attrs), start=1):
                    residue_rows.append({
                        'sequence_id': name,
                        'position': i,
                        'amino_acid': aa,
                        'attribution': float(value),
                        'abs_attribution': float(abs(value)),
                        'explained_class': target_class,
                    })
                
                # 提取绝对贡献最高的前 10 个残基
                k = min(10, len(seq))
                for idx in np.argsort(-abs_attrs)[:k]:
                    top_rows.append({
                        'sequence_id': name,
                        'position': int(idx + 1),
                        'amino_acid': seq[idx],
                        'attribution': float(attrs[idx]),
                        'abs_attribution': float(abs_attrs[idx]),
                        'explained_class': target_class,
                    })

                # 保存单条序列的 IG 残基归因热图
                if HAS_MATPLOTLIB:
                    save_ig_heatmap(name, seq, attrs, interp_dir)

            except Exception as e:
                logging.warning(f" 序列 {name} 计算 Integrated Gradients 失败: {str(e)}")

            sample_count += 1
        if sample_count >= max_ig_samples:
            break

    # 导出 IG 统计报表到 CSV
    def write_csv(filename, rows):
        if not rows:
            return
        path = interp_dir / filename
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv('residue_attributions.csv', residue_rows)
    write_csv('top_residues.csv', top_rows)
    write_csv('sequence_attribution_summary.csv', summary_rows)

    logging.info(f"分析完成！所有可视化图表与归因数据已安全保存在: {interp_dir.resolve()}")


# =============================================================
# 辅助函数：Integrated Gradients 核心实现与下游复现路径
# =============================================================

def get_residue_embeddings(model, name: str, sequence: str) -> torch.Tensor:
    data = [(name, sequence)]
    _, _, tokens = model.converter(data)
    tokens = tokens.to(model.device)
    layer_idx = model._get_last_layer_idx()
    with torch.no_grad():
        result = model.model_esm(tokens, repr_layers=[layer_idx], return_contacts=False)
        reps = result['representations'][layer_idx][:, 1:-1, :]
    reps = reps[:, :len(sequence), :].detach()
    return reps


def downstream_logits(model, reps: torch.Tensor) -> torch.Tensor:
    x = reps.transpose(1, 2).contiguous()
    for block in model.blocks:
        x, _ = block(x)
    final_repr = x.transpose(1, 2).contiguous()
    per_residue_logits = model.per_residue_classifier(final_repr)
    return per_residue_logits.mean(dim=1)


def integrated_gradients(model, sequence: str, name: str, target_class: int, steps: int = 16):
    reps = get_residue_embeddings(model, name, sequence)  # (1,L,C)
    baseline = torch.zeros_like(reps)
    delta = reps - baseline
    grad_sum = torch.zeros_like(reps)

    for i, alpha in enumerate(torch.linspace(0.0, 1.0, steps, device=reps.device)):
        interp = (baseline + alpha * delta).detach().requires_grad_(True)
        logits = downstream_logits(model, interp)
        score = logits[0, target_class]
        grad = torch.autograd.grad(score, interp, retain_graph=False, create_graph=False)[0]
        weight = 0.5 if i == 0 or i == steps - 1 else 1.0
        grad_sum += weight * grad

    avg_grad = grad_sum / (steps - 1)
    attr = (delta * avg_grad).sum(dim=-1)[0]  # (L,)
    
    with torch.no_grad():
        score_input = downstream_logits(model, reps)[0, target_class].item()
        score_base = downstream_logits(model, baseline)[0, target_class].item()
    completeness_delta = float(attr.sum().item() - (score_input - score_base))
    
    return attr.detach().cpu().numpy(), score_input, score_base, completeness_delta


def save_ig_heatmap(name: str, sequence: str, attr: np.ndarray, out_dir: Path):
    if not HAS_MATPLOTLIB:
        return
    safe_name = ''.join(c if c.isalnum() or c in '._-' else '_' for c in name)[:80] or 'sequence'
    chunk_size = 100
    chunks = [(i, sequence[i:i+chunk_size], attr[i:i+chunk_size]) for i in range(0, len(sequence), chunk_size)]
    fig_h = max(2.0, 0.7 * len(chunks) + 1.2)
    
    fig, axes = plt.subplots(len(chunks), 1, figsize=(min(18, max(10, chunk_size * 0.13)), fig_h), squeeze=False)
    vmax = max(float(np.max(np.abs(attr))), 1e-8)
    
    for ax, (start, seq_chunk, vals) in zip(axes[:, 0], chunks):
        ax.imshow(vals[np.newaxis, :], aspect='auto', cmap='coolwarm', vmin=-vmax, vmax=vmax)
        ax.set_yticks([])
        ax.set_xticks(np.arange(len(seq_chunk)))
        ax.set_xticklabels(list(seq_chunk), fontsize=6)
        ax.set_xlabel(f'Residue position {start+1}–{start+len(seq_chunk)}')
        ax.tick_params(axis='x', length=0)
        
    fig.suptitle(f'Integrated Gradients Attributions: {name}', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f'{safe_name}_ig_heatmap.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
