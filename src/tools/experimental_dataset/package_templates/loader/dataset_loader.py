"""Standalone loader for the synthetic EMG gesture dataset.

Needs only numpy and pandas (pyarrow for the parquet metadata; a CSV fallback exists).  No torch, no project code.

    from dataset_loader import EMGDataset
    ds = EMGDataset("path/to/portable_training_dataset", split="train")
    x, y, meta = ds[0]            # x: (T, 8) float32, y: label weights (n_classes,), meta: dict
    for batch in ds.batches(64):  # padded batches, variable lengths handled
        batch["x"], batch["lengths"], batch["y"], batch["mask"]

Samples have DIFFERENT lengths (frames at 50 Hz); missing values are NaN in the stored data and are replaced by
`fill_missing` when loaded (set it to None to keep the NaN).
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict

import numpy as np
import pandas as pd

N_CHANNELS = 8


class EMGDataset:
    def __init__(self, root, split="train", scheme="default", categories=None, validity=("valid",),
                 supervised_only=True, label_mode="soft", fill_missing=0.0, include_original=True,
                 persons=None, labels=None, cache_shards=3):
        """
        split          'train' | 'validation' | 'test' | 'all' | 'excluded'
        scheme         'default' (source-group split, every person in every split)
                       'person_holdout' (whole people held out, see documentation/DATASET_FORMAT.md)
        categories     None (all) or a list such as ['original', 'conservative', 'noise_heavy']
        validity       which validity classes to keep: valid | ambiguous | unverified | invalid  (None = all)
        supervised_only  keep only rows with use_for_supervised == True
        label_mode     'soft' -> y is the weight vector; 'hard' -> y is the index of the primary label
        """
        self.root = os.path.abspath(root)
        self.classes = json.load(open(os.path.join(self.root, "metadata", "classes.json"), encoding="utf-8"))["classes"]
        self.class_index = {c: i for i, c in enumerate(self.classes)}
        pq = os.path.join(self.root, "metadata", "samples_metadata.parquet")
        if os.path.exists(pq):
            cols = None
            meta = pd.read_parquet(pq, columns=cols)
        else:
            meta = pd.read_csv(os.path.join(self.root, "metadata", "samples_metadata.csv"))
        col = "split" if scheme == "default" else "split_person_holdout"
        if scheme not in ("default", "person_holdout"):
            raise ValueError("scheme must be 'default' or 'person_holdout'")
        if split != "all":
            meta = meta[meta[col] == split]
        if categories is not None:
            meta = meta[meta.category.isin(categories)]
        elif not include_original:
            meta = meta[meta.category != "original"]
        if validity is not None:
            meta = meta[meta.validity.isin(validity)]
        if supervised_only:
            meta = meta[meta.use_for_supervised]
        if persons is not None:
            meta = meta[meta.person.isin(persons)]
        if labels is not None:
            meta = meta[meta.primary_label.isin(labels)]
        self.meta = meta.reset_index(drop=True)
        self.label_mode = label_mode
        self.fill_missing = fill_missing
        self._cache = OrderedDict()
        self._cache_n = cache_shards

    def __len__(self):
        return len(self.meta)

    def _shard(self, rel):
        if rel in self._cache:
            self._cache.move_to_end(rel)
            return self._cache[rel]
        z = np.load(os.path.join(self.root, rel), allow_pickle=False)
        lengths = z["lengths"]
        sh = dict(lengths=lengths, offsets=np.concatenate([[0], np.cumsum(lengths)]), data=z["data"],
                  label_soft=z["label_soft"], active=z["active"], ids=z["ids"])
        self._cache[rel] = sh
        while len(self._cache) > self._cache_n:
            self._cache.popitem(last=False)
        return sh

    def get(self, i):
        r = self.meta.iloc[i]
        sh = self._shard(r["shard"])
        k = int(r["row"])
        x = sh["data"][sh["offsets"][k]:sh["offsets"][k + 1]].astype(np.float32)
        if self.fill_missing is not None:
            x = np.nan_to_num(x, nan=self.fill_missing)
        w = sh["label_soft"][k].astype(np.float32)
        return x, w, r

    def __getitem__(self, i):
        x, w, r = self.get(i)
        y = w if self.label_mode == "soft" else int(np.argmax(w))
        return x, y, {k: r[k] for k in ("sample_id", "category", "person", "primary_label", "label_type", "validity",
                                         "realism", "split", "active_start", "active_end", "source_ids")}

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def batches(self, batch_size=64, shuffle=False, seed=0, pad_to=None, drop_last=False):
        """padded batches; mask is 1 where a frame is real.  Sorting by shard keeps reads sequential when shuffle=False."""
        idx = np.arange(len(self))
        if shuffle:
            np.random.default_rng(seed).shuffle(idx)
        for s in range(0, len(idx), batch_size):
            sel = idx[s:s + batch_size]
            if drop_last and len(sel) < batch_size:
                break
            items = [self[int(i)] for i in sel]
            lens = np.array([len(it[0]) for it in items], dtype=np.int32)
            T = int(pad_to or lens.max())
            X = np.zeros((len(items), T, N_CHANNELS), np.float32)
            M = np.zeros((len(items), T), np.uint8)
            for j, (x, _, _) in enumerate(items):
                n = min(len(x), T)
                X[j, :n] = x[:n]
                M[j, :n] = 1
            yield dict(x=X, lengths=np.minimum(lens, T), mask=M, y=np.stack([np.asarray(it[1]) for it in items]),
                       meta=[it[2] for it in items])

    def class_counts(self):
        return self.meta.primary_label.value_counts().to_dict()

    def to_torch(self):
        """optional: wraps this dataset for PyTorch (torch is imported only here, never required)"""
        import torch

        outer = self

        class _DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(outer)

            def __getitem__(self, i):
                x, y, m = outer[i]
                return torch.from_numpy(x), torch.as_tensor(y), m

        return _DS()
