"""
contrastive.py  --  contrastive learning components for DeepDTAGen.

Added for FYP: "Binding-Aware Molecule Generation for Drug Discovery".

Design notes
------------
The projection heads attach to the PRE-STOCHASTIC features:

    PMVO            graph-level drug representation, output of Drug_FCs
    Protein_vector  output of GatedCNN.Protein_FC

Both are [B, 128] and both feed the affinity prediction head. They are NOT
the VAE latent (AMVO) -- putting a contrastive loss on a reparameterised
sample would fight the KL term and make the objective hard to interpret.

The loss is symmetric InfoNCE (CLIP-style). For each drug-target pair in a
batch, the matched partner is the positive and the other in-batch partners
are negatives.

IMPORTANT -- in-batch negatives are the NAIVE strategy. A drug elsewhere in
the batch may well bind the anchor's target; you just have no measurement
saying so. That false-negative problem is exactly what the KIBA audit
quantified, and it is what the CSV-based negative sets are for. Treat
in-batch negatives as the baseline condition to beat, not the final method.

`mask_duplicate_targets` removes the one case of false negative you CAN
detect for free: two rows in the same batch sharing a target protein.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """Two-layer MLP onto the unit sphere.

    Standard practice: contrast in a projected space rather than directly
    on the representation, so the contrastive objective does not
    over-constrain the features the prediction head needs.
    """

    def __init__(self, in_dim, out_dim=128, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def target_ids_from_batch(target_tensor):
    """Exact per-batch ids for identical protein sequences.

    data.target is [B, 1000] of encoded residues. torch.unique over rows
    gives an exact grouping -- no hashing, no collisions.
    """
    _, inverse = torch.unique(target_tensor, dim=0, return_inverse=True)
    return inverse


def info_nce(z_drug, z_prot, temperature=0.1, target_ids=None):
    """Symmetric InfoNCE between projected drug and protein embeddings.

    z_drug, z_prot : [B, D], already L2-normalised by ProjectionHead
    target_ids     : [B] optional. Entries sharing an id are masked out of
                     each other's negatives (same protein, so not a
                     legitimate negative).

    Returns a scalar.
    """
    if z_drug.shape != z_prot.shape:
        raise ValueError(f"shape mismatch: {z_drug.shape} vs {z_prot.shape}")
    if z_drug.shape[0] < 2:
        # a single-row batch has no negatives; contribute nothing
        return z_drug.new_zeros(())

    logits = z_drug @ z_prot.t() / temperature          # [B, B]
    labels = torch.arange(logits.size(0), device=logits.device)

    if target_ids is not None:
        same = target_ids.view(-1, 1) == target_ids.view(1, -1)
        same.fill_diagonal_(False)                       # keep the positive
        # symmetric mask, so the same one works for logits.t()
        logits = logits.masked_fill(same, float("-inf"))

    loss_d2p = F.cross_entropy(logits, labels)
    loss_p2d = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_d2p + loss_p2d)


def triplet_info_nce(z_prot, z_pos, z_neg, temperature=0.1, valid=None):
    """InfoNCE against explicitly constructed negatives.

    z_prot : [B, D]     projected protein (the anchor)
    z_pos  : [B, D]     projected drug that binds it
    z_neg  : [B, k, D]  projected drugs that do not
    valid  : [B] bool   anchors with a legitimate pair; others are dropped

    Each anchor gets its own (1 + k) softmax: the true binder against its
    own negatives. Unlike the in-batch version, no drug from another
    anchor's row is used as a negative -- those would be unmeasured
    pairs, which is exactly the assumption this is meant to avoid.

    Returns a scalar averaged over valid anchors, or 0 if there are none.
    """
    if valid is not None:
        if valid.sum() == 0:
            return z_prot.new_zeros(())
        z_prot, z_pos, z_neg = z_prot[valid], z_pos[valid], z_neg[valid]

    pos_sim = (z_prot * z_pos).sum(-1, keepdim=True)          # [B, 1]
    neg_sim = torch.bmm(z_neg, z_prot.unsqueeze(-1)).squeeze(-1)  # [B, k]

    logits = torch.cat([pos_sim, neg_sim], dim=1) / temperature
    labels = torch.zeros(logits.size(0), dtype=torch.long,
                         device=logits.device)
    return F.cross_entropy(logits, labels)
