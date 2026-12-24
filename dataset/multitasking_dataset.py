# dataset/multitasking_dataset.py
import random
import torch
from torch.utils.data import Dataset
from .fasta_dataset import FastaDataset


class SemiSupervisedTernaryDataset(Dataset):
    def __init__(
        self,
        unlabeled_path,
        thermo_path,
        halo_path,
        max_cache=10000,
        max_per_class=None  # None=不限制
    ):
        # 读取数据
        if unlabeled_path and unlabeled_path.strip():
            self.unlabeled = FastaDataset(unlabeled_path, label=0)
        else:
            class Empty:
                def __len__(self): return 0
                def __getitem__(self, idx): raise IndexError("Empty dataset")
            self.unlabeled = Empty()

        self.thermo = FastaDataset(thermo_path, label=1)
        self.halo   = FastaDataset(halo_path,   label=2)

        # 限制每类数量
        self.max_per_class = max_per_class
        self.unlabeled = self._limit_dataset(self.unlabeled, max_per_class)
        self.thermo    = self._limit_dataset(self.thermo,    max_per_class)
        self.halo      = self._limit_dataset(self.halo,      max_per_class)

        self.max_cache = max_cache
        self._build_cache()

        print(f"Unlabeled: {len(self.unlabeled)}, "
              f"Thermo: {len(self.thermo)}, "
              f"Halo: {len(self.halo)}")

    def _limit_dataset(self, dataset, max_n):
        if max_n is None or len(dataset) <= max_n:
            return dataset
        indices = random.sample(range(len(dataset)), max_n)
        class Limited:
            def __len__(self): return len(indices)
            def __getitem__(self, i): return dataset[indices[i]]
        return Limited()

    def _build_cache(self):
        self.pools = {
            0: list(range(len(self.unlabeled))),
            1: list(range(len(self.thermo))),
            2: list(range(len(self.halo)))
        }
        self.ptr = {k: 0 for k in self.pools}

    def __len__(self):
        lengths = []
        if len(self.unlabeled) > 0:
            lengths.append(len(self.unlabeled))
        if len(self.thermo) > 0:
            lengths.append(len(self.thermo))
        if len(self.halo) > 0:
            lengths.append(len(self.halo))
        if not lengths:
            return 0
        return max(lengths) * len(lengths)

    def _get_one(self, cls):
        pool = self.pools[cls]
        if not pool:
            raise ValueError(f"Class {cls} is empty!")
        if self.ptr[cls] >= len(pool):
            random.shuffle(pool)
            self.ptr[cls] = 0
        idx = pool[self.ptr[cls]]
        self.ptr[cls] += 1
        if cls == 0: return self.unlabeled[idx]
        if cls == 1: return self.thermo[idx]
        return self.halo[idx]

    def __getitem__(self, idx):
        # 动态获取可用类别
        valid_classes = []
        if len(self.unlabeled) > 0: valid_classes.append(0)
        if len(self.thermo) > 0:    valid_classes.append(1)
        if len(self.halo) > 0:      valid_classes.append(2)

        if not valid_classes:
            raise ValueError("No valid classes!")

        cls = valid_classes[idx % len(valid_classes)]
        seq, label = self._get_one(cls)

        if cls == 0 and random.random() < 0.95:
            label = -100

        return seq, label

    @staticmethod
    def collate_fn(batch):
        seqs, labs = zip(*batch)
        return list(seqs), torch.tensor(labs, dtype=torch.long)