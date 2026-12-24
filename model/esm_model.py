# efficient_laccase_model_final.py
# 保持原始输入格式 (List[Tuple[str, str]])，完美修复梯度、Padding污染与动态分类头

import torch
import torch.nn as nn
import esm
from contextlib import nullcontext
from typing import List, Tuple, Optional, Union


# -----------------------------
# ELA1d: 高效局部注意力增强模块
# -----------------------------
class ELA1d(nn.Module):
    """
    Efficient Local Attention 1D:
    Depthwise Conv + Pointwise Conv + SE Attention + Residual
    输入/输出: (B, C, L)
    """
    def __init__(self, channels: int, kernel: int = 7, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)

        self.dw = nn.Conv1d(channels, channels, kernel, padding=kernel//2, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid()
        )
        self.act = nn.SiLU()
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x):
        residual = x
        x = self.act(self.norm(self.pw(self.dw(x))))
        x = x * self.se(x)
        return x + residual, x


# -----------------------------
# LaccaseModel 最终完善版
# -----------------------------
class LaccaseModel(nn.Module):
    """
    高效 Laccase 活性预测模型
    输入: List[Tuple[name, sequence]] （保持与最初设计一致）
    输出: 
        - 默认: 序列级 logits (B, output_dim)
        - return_attn=True: + (local_attns, None)
        - return_repr=True: + final_repr (B, L, C)
    """
    def __init__(self,
                 pretrained_model_path: str,
                 num_blocks: int = 2,
                 channels: int = 1280,
                 kernel_size: int = 7,
                 output_dim: int = 2,          # <--- 支持动态调整类别数（如二分类传2，三分类传3）
                 freeze_esm: bool = True,
                 use_cls_token: bool = True,
                 cls_weight: float = 0.5,
                 pad_idx: int = 1):            # ESM 默认 pad token id
        super().__init__()
        self.use_cls_token = use_cls_token
        self.cls_weight = cls_weight
        self.pad_idx = pad_idx
        self.output_dim = output_dim

        # 1. 加载 ESM 预训练模型及分词器
        try:
            self.model_esm, self.alphabet = esm.pretrained.load_model_and_alphabet_local(
                pretrained_model_path
            )
        except FileNotFoundError:
            raise FileNotFoundError(f"ESM 模型未找到: {pretrained_model_path}")

        self.converter = self.alphabet.get_batch_converter()
        self.embed_dim = channels
        self.freeze_esm = freeze_esm

        # 冻结 ESM 主干
        if freeze_esm:
            for p in self.model_esm.parameters():
                p.requires_grad = False
            self.model_esm.eval()

        # 2. ELA 局部增强模块
        self.blocks = nn.ModuleList([
            ELA1d(channels, kernel_size) for _ in range(num_blocks)
        ])

        # 3. 动态分类头（维度由 output_dim 决定）
        self.per_residue_classifier = nn.Linear(channels, output_dim)
        self.final_classifier = nn.Linear(channels, output_dim)

        self._device = None
        self._last_layer_idx = None

    @property
    def device(self):
        if self._device is None:
            self._device = next(self.model_esm.parameters()).device
        return self._device

    def to(self, device):
        self._device = device
        super().to(device)
        self._last_layer_idx = None
        return self

    def _get_last_layer_idx(self):
        if self._last_layer_idx is not None:
            return self._last_layer_idx
        if hasattr(self.model_esm, "layers"):
            idx = len(self.model_esm.layers) - 1
        elif hasattr(self.model_esm, "encoder") and hasattr(self.model_esm.encoder, "layers"):
            idx = len(self.model_esm.encoder.layers) - 1
        else:
            idx = getattr(self.model_esm, "num_layers", 0) - 1
        self._last_layer_idx = idx
        return idx

    def forward(self,
                data: List[Tuple[str, str]],
                return_attn: bool = False,
                return_repr: bool = False,
                use_amp: bool = True) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        
        if not data:
            raise ValueError("输入数据不能为空")

        # 1. 模型内部自动完成分词与批处理转换
        _, _, tokens = self.converter(data)
        tokens = tokens.to(self.device)
        last_layer_idx = self._get_last_layer_idx()

        # 2. 获取 ESM 表示（如果冻结 ESM 则用 no_grad 节省显存）
        ctx = nullcontext() if (not self.freeze_esm) else torch.no_grad()
        with ctx:
            result = self.model_esm(
                tokens,
                repr_layers=[last_layer_idx],
                return_contacts=False
            )
        
        reps = result["representations"][last_layer_idx]  # (B, L_padded, C)

        # 3. 剥离首尾的 <cls> 和 <eos>，并构建有效残基 Mask（剔除 padding 污染）
        if reps.size(1) > 2:
            seq_reps = reps[:, 1:-1, :]  # (B, L_seq, C)
            token_mask = (tokens[:, 1:-1] != self.pad_idx).float()  # (B, L_seq)
        else:
            seq_reps = reps
            token_mask = torch.ones(reps.size(0), reps.size(1), device=reps.device)

        # 修复梯度断裂：确保冻结 ESM 时，下游模块依然能接收到带梯度的张量流
        if self.freeze_esm:
            seq_reps = seq_reps.detach().clone().requires_grad_(True)

        x = seq_reps.transpose(1, 2).contiguous()  # (B, C, L_seq)
        local_attns = []

        autocast_ctx = torch.cuda.amp.autocast(enabled=use_amp) if use_amp and self.device.type == 'cuda' else nullcontext()
        with autocast_ctx:
            # 4. ELA 局部特征增强
            for block in self.blocks:
                x, ela_attn = block(x)
                local_attns.append(ela_attn)

            final_repr = x.transpose(1, 2).contiguous()  # (B, L_seq, C)

            # 5. 逐残基预测
            per_residue_logits = self.per_residue_classifier(final_repr)  # (B, L_seq, output_dim)

            # 6. 带 Mask 的平均池化（严格排除 padding 干扰）
            mask_expanded = token_mask.unsqueeze(-1)  # (B, L_seq, 1)
            sum_reps = (final_repr * mask_expanded).sum(dim=1)  # (B, C)
            valid_lens = mask_expanded.sum(dim=1).clamp(min=1.0)  # (B, 1)
            mean_pooled = sum_reps / valid_lens  # (B, C)

            # 7. 融合 CLS Token 与 Mean Pooled
            if self.use_cls_token:
                cls_repr = reps[:, 0, :]  # (B, C)
                seq_pooled = self.cls_weight * cls_repr + (1 - self.cls_weight) * mean_pooled
            else:
                seq_pooled = mean_pooled

            # 8. 激活最终分类头（修复死代码问题，正确输出预测结果）
            seq_logits = self.final_classifier(seq_pooled)  # (B, output_dim)
            output = seq_logits

        # 9. 组装返回值
        returns = [output]

        if return_attn:
            returns.append((local_attns, None))

        if return_repr:
            returns.append(final_repr)

        return tuple(returns) if len(returns) > 1 else returns[0]

    # -------------------------------------------------------------
    # 智能权重加载（支持二分类、三分类等任务平滑切换与迁移）
    # -------------------------------------------------------------
    @classmethod
    def from_pretrained(cls,
                        pretrained_model_path: str,
                        state_dict_path: Optional[str] = None,
                        output_dim: int = 2,
                        **kwargs):
        model = cls(pretrained_model_path, output_dim=output_dim, **kwargs)
        
        if state_dict_path is not None:
            print(f"正在从 {state_dict_path} 加载下游权重 (目标类别数: {output_dim})...")
            loaded_state_dict = torch.load(state_dict_path, map_location='cpu')
            current_state_dict = model.state_dict()

            # 自动过滤分类头形状不匹配的层（如从二分类切到三分类时，分类头维度改变会自动跳过并重新初始化）
            filtered_state_dict = {}
            for k, v in loaded_state_dict.items():
                if k in current_state_dict and v.shape == current_state_dict[k].shape:
                    filtered_state_dict[k] = v
                else:
                    print(f"?? 跳过权重层 {k}：形状不匹配（旧: {v.shape} vs 新: {current_state_dict.get(k, 'None').shape}），将重新随机初始化。")

            model.load_state_dict(filtered_state_dict, strict=False)
            print("下游权重加载完成（ESM与ELA复用成功，分类头已适配新类别数）")
            
        return model