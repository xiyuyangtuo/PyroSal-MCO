# fasta_dataset.py
import torch
from torch.utils.data import Dataset
from utils.fasta import read_fasta

class FastaDataset(Dataset):
    def __init__(self, fasta_file, label=None, max_len=1020):
        """
        Args:
            fasta_file: FASTA 文件路径
            label: 所有序列的统一标签 (int: 0 or 1), 可为 None
            max_len: 最大序列长度过滤
        """
        super().__init__()
        self.fasta_file = fasta_file
        self.label = label  # 统一标签（int）
        self.max_len = max_len

        # ① 读取 FASTA
        raw_list = read_fasta(fasta_file)  # [(id, seq), ...]

        # ② 过滤长度
        self.fasta_list = [
            (sid, seq) for sid, seq in raw_list
            if len(seq) <= self.max_len
        ]

        # ③ 如果有 label，检查是否是 int（不再检查长度）
        if self.label is not None and not isinstance(self.label, int):
            raise ValueError("label 必须是 int 类型（0 或 1），表示统一标签")

    def __len__(self):
        return len(self.fasta_list)

    def __getitem__(self, index):
        item = self.fasta_list[index]
        if self.label is None:
            return item  # (id, seq)
        else:
            return item, self.label  # (id, seq), label

    @staticmethod
    def collate_fn(batch):
        return batch  # 交给上层处理