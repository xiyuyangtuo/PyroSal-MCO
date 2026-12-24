# dataset.py
import random
import torch
from torch.utils.data import Dataset
from .fasta_dataset import FastaDataset

class BalancedTrainingDataset(Dataset):
    """
    高效平衡采样：每个 batch 中正负样本 1:1
    支持 dynamic_negative_sampling（训练时随机抽）
    """
    def __init__(self, positive_path, negative_path, dynamic_negative_sampling=False, max_cache=10000):
        self.pos_data = FastaDataset(positive_path, label=1)
        self.neg_data = FastaDataset(negative_path, label=0)
        self.dynamic = dynamic_negative_sampling
        self.max_cache = max_cache

        # 预缓存负样本（避免每次 random.choice 慢）
        if not self.dynamic:
            self.neg_indices = list(range(len(self.neg_data)))
        else:
            # 缓存部分负样本索引，定期刷新
            self.neg_cache = random.sample(range(len(self.neg_data)), min(max_cache, len(self.neg_data)))
            self.cache_ptr = 0

        print(f"Positive: {len(self.pos_data)}, Negative: {len(self.neg_data)}")

    def __len__(self):
        # 每个 epoch 返回 2 * pos_size（正负各一半）
        return len(self.pos_data) * 2

    def _refresh_cache(self):
        if self.dynamic:
            self.neg_cache = random.sample(range(len(self.neg_data)), min(self.max_cache, len(self.neg_data)))
            self.cache_ptr = 0

    def __getitem__(self, idx):
        # 前一半：正样本
        if idx < len(self.pos_data):
            return self.pos_data[idx]
        else:
            # 后一半：负样本（动态或顺序）
            neg_idx = idx - len(self.pos_data)
            if self.dynamic:
                if self.cache_ptr >= len(self.neg_cache):
                    self._refresh_cache()
                real_idx = self.neg_cache[self.cache_ptr % len(self.neg_cache)]
                self.cache_ptr += 1
            else:
                real_idx = self.neg_indices[neg_idx % len(self.neg_indices)]
            return self.neg_data[real_idx]

    @staticmethod
    def collate_fn(batch):
        sequences, labels = zip(*batch)
        return list(sequences), torch.tensor(labels, dtype=torch.long)