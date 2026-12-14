"""
negative_sampler.py  --  binding-aware negative pair construction.

This is the research contribution. In-batch negatives (the default in
contrastive.py) treat every other drug in the minibatch as a non-binder,
which is wrong often enough to matter: the KIBA audit put an upper bound
of ~21% on how often a randomly chosen unmeasured pair is actually a
binder. This module builds negatives that the data supports.

Three strategies, matching the audit:

  within_target   The negative is a drug MEASURED to bind this target
                  weakly. Experimental support, no false negatives.
                  Also the one that directly expresses selectivity:
                  "binds X strongly, Y weakly, same protein".

  random_unobs    The negative is any drug with no measurement against
                  this target. Unlimited supply, carries the full
                  false-negative risk. The naive baseline.

  random_safe     random_unobs, skipping targets where more than half of
                  measured drugs bind strongly -- where false negatives
                  concentrate.

Everything is derived from the processed tensors themselves rather than
from the raw KIBA matrix, because the processed data is what the model
actually sees. Identity comes from exact tensor equality:

    same `target` row      -> same protein
    same `target_seq` row  -> same drug (it is the tokenised SMILES)

so no tokeniser, no SMILES matching, no dependence on the authors'
preprocessing details.

A note on anchors: within_target needs the anchor pair itself to be a
STRONG binder, otherwise "positive" is meaningless. Anchors that fail
this are masked out of the loss rather than silently contributing a
nonsense pair. The fraction of usable anchors is reported at build time
and is worth quoting in the report.
"""

import numpy as np
import torch


class NegativeSampler:

    def __init__(self, dataset, strong=12.1, weak=11.2,
                 strategy="within_target", promiscuity_cut=0.5,
                 seed=0, verbose=True):
        if strategy not in ("within_target", "random_unobs", "random_safe"):
            raise ValueError(f"unknown strategy: {strategy}")
        if weak >= strong:
            raise ValueError("weak threshold must be below strong")

        self.dataset = dataset
        self.strategy = strategy
        self.strong = strong
        self.weak = weak
        self.rng = np.random.default_rng(seed)

        n = len(dataset)
        if verbose:
            print(f"[negatives] indexing {n:,} samples ({strategy})...")

        # ---- identities -------------------------------------------------
        store = getattr(dataset, "_data", None) or getattr(dataset, "data")
        self.y = store.y.view(-1).float().numpy()
        self.target_id = _row_ids(store.target.view(n, -1))
        self.drug_id = _row_ids(store.target_seq.view(n, -1))

        n_targets = int(self.target_id.max()) + 1
        n_drugs = int(self.drug_id.max()) + 1

        # ---- per-target pools -------------------------------------------
        # strong_by_target[t] : sample indices, this target, strong binder
        # weak_by_target[t]   : sample indices, this target, weak binder
        self.strong_by_target = [[] for _ in range(n_targets)]
        self.weak_by_target = [[] for _ in range(n_targets)]
        for i in range(n):
            t = self.target_id[i]
            if self.y[i] >= strong:
                self.strong_by_target[t].append(i)
            elif self.y[i] <= weak:
                self.weak_by_target[t].append(i)
        self.strong_by_target = [np.asarray(v, dtype=np.int64)
                                 for v in self.strong_by_target]
        self.weak_by_target = [np.asarray(v, dtype=np.int64)
                               for v in self.weak_by_target]

        # one representative sample index per drug, for fetching its graph
        self.sample_for_drug = np.full(n_drugs, -1, dtype=np.int64)
        for i in range(n):
            d = self.drug_id[i]
            if self.sample_for_drug[d] < 0:
                self.sample_for_drug[d] = i

        # observed (drug, target) pairs, for the random strategies
        self.observed = np.zeros((n_drugs, n_targets), dtype=bool)
        self.observed[self.drug_id, self.target_id] = True

        # which targets are promiscuous (most measured drugs bind strongly)
        measured_per_target = self.observed.sum(axis=0)
        strong_per_target = np.array(
            [len(v) for v in self.strong_by_target], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = strong_per_target / np.maximum(measured_per_target, 1)
        self.promiscuous = rate > promiscuity_cut

        self.n_targets, self.n_drugs = n_targets, n_drugs
        self._report(verbose)

    # ------------------------------------------------------------------

    def _report(self, verbose):
        """Count usable anchors. Worth knowing before training, not after."""
        n = len(self.y)
        is_strong = self.y >= self.strong
        usable = np.zeros(n, dtype=bool)
        for i in range(n):
            if not is_strong[i]:
                continue
            t = self.target_id[i]
            if self.strategy == "within_target":
                usable[i] = len(self.weak_by_target[t]) > 0
            elif self.strategy == "random_safe":
                usable[i] = (not self.promiscuous[t]
                             and (~self.observed[:, t]).any())
            else:
                usable[i] = (~self.observed[:, t]).any()

        self.usable_mask = usable
        if verbose:
            print(f"[negatives] {self.n_drugs:,} drugs, "
                  f"{self.n_targets:,} targets")
            print(f"[negatives] {int(is_strong.sum()):,} strong-binder "
                  f"anchors ({is_strong.mean():.1%} of samples)")
            print(f"[negatives] {int(usable.sum()):,} usable anchors "
                  f"({usable.mean():.1%}) -- the rest are masked out")
            if self.strategy == "random_safe":
                print(f"[negatives] skipping {int(self.promiscuous.sum())} "
                      f"promiscuous targets")
            if usable.mean() < 0.05:
                print("[negatives] WARNING: under 5% of samples can anchor "
                      "a pair. Check your thresholds.")

    # ------------------------------------------------------------------

    def sample(self, anchor_indices, k=1):
        """Negative sample indices for a batch of anchors.

        Returns (neg_idx [B, k] int64, valid [B] bool). Entries where
        valid is False carry filler indices and must be excluded from the
        loss -- the caller is responsible for that.
        """
        anchors = np.asarray(anchor_indices, dtype=np.int64).reshape(-1)
        B = len(anchors)
        neg = np.zeros((B, k), dtype=np.int64)
        valid = np.zeros(B, dtype=bool)

        for b, i in enumerate(anchors):
            if not self.usable_mask[i]:
                continue
            t = self.target_id[i]

            if self.strategy == "within_target":
                pool = self.weak_by_target[t]
                if len(pool) == 0:
                    continue
                neg[b] = self.rng.choice(pool, size=k,
                                         replace=len(pool) < k)
            else:
                unobserved = np.flatnonzero(~self.observed[:, t])
                if len(unobserved) == 0:
                    continue
                drugs = self.rng.choice(unobserved, size=k,
                                        replace=len(unobserved) < k)
                neg[b] = self.sample_for_drug[drugs]

            valid[b] = True

        return torch.from_numpy(neg), torch.from_numpy(valid)

    def negative_batch(self, neg_idx):
        """Collate the negatives' graphs into one PyG Batch."""
        from torch_geometric.data import Batch
        flat = neg_idx.reshape(-1).tolist()
        return Batch.from_data_list([self.dataset[j] for j in flat])


# ----------------------------------------------------------------------

def _row_ids(rows):
    """Exact integer id per distinct row, via byte-level grouping.

    torch.unique(dim=0) on a [98545, 1000] int64 tensor is slow and
    memory-hungry. Hashing the raw bytes of a narrowed dtype is exact
    (identical bytes <=> identical row) and fast.
    """
    arr = rows.cpu().numpy()
    if arr.min() < np.iinfo(np.int16).min or arr.max() > np.iinfo(np.int16).max:
        narrowed = arr.astype(np.int64)
    else:
        narrowed = arr.astype(np.int16)
    narrowed = np.ascontiguousarray(narrowed)

    seen, ids = {}, np.empty(len(arr), dtype=np.int64)
    for i in range(len(arr)):
        key = narrowed[i].tobytes()
        idx = seen.get(key)
        if idx is None:
            idx = len(seen)
            seen[key] = idx
        ids[i] = idx
    return ids


class IndexedDataset(torch.utils.data.Dataset):
    """Wrap a dataset so each sample carries its own index.

    The sampler works in index space, so the training loop has to know
    which samples a batch came from. PyG collates the extra `sample_idx`
    attribute into a [B] tensor automatically.
    """

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        d = self.base[i]
        d.sample_idx = torch.tensor([i], dtype=torch.long)
        return d
