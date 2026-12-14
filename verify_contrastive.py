"""
verify_contrastive.py  --  checks the contrastive patch before any training.

Run from the repo root:

    python verify_contrastive.py

Three things are checked:

  1. InfoNCE behaves (shapes, aligned embeddings score low, masking works)
  2. con_weight=0 adds no parameters
  3. con_weight=0 does not disturb the RNG stream, so every shared
     parameter initialises identically to the con_weight>0 model --
     which is what makes "--con_weight 0 reproduces the baseline" true
     rather than hopeful.

Needs no data and no GPU. Seconds on a laptop.
"""

import pickle
import sys

import torch

from contrastive import ProjectionHead, info_nce, target_ids_from_batch


OK = "  ok   "
FAIL = "  FAIL "
failures = []


def check(name, condition, detail=""):
    print((OK if condition else FAIL) + name + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(name)


# ---------------------------------------------------------------- InfoNCE

def test_info_nce():
    print("\n--- InfoNCE ---")
    torch.manual_seed(0)
    B, D = 8, 16

    zd = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    zp = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)

    loss = info_nce(zd, zp, temperature=0.1)
    check("returns a scalar", loss.dim() == 0, f"shape {tuple(loss.shape)}")
    check("finite on random input", torch.isfinite(loss).item(),
          f"{loss.item():.4f}")

    # perfectly aligned pairs should score far better than random ones
    aligned = info_nce(zd, zd.clone(), temperature=0.1)
    check("aligned beats random", aligned.item() < loss.item(),
          f"aligned {aligned.item():.4f} < random {loss.item():.4f}")

    # gradients must reach both inputs
    zd_g = zd.clone().requires_grad_(True)
    zp_g = zp.clone().requires_grad_(True)
    info_nce(zd_g, zp_g, temperature=0.1).backward()
    check("gradient reaches drug side", zd_g.grad.abs().sum().item() > 0)
    check("gradient reaches protein side", zp_g.grad.abs().sum().item() > 0)

    # duplicate-target masking
    tids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    masked = info_nce(zd, zp, temperature=0.1, target_ids=tids)
    check("masked variant is finite", torch.isfinite(masked).item(),
          f"{masked.item():.4f}")
    check("masking changes the loss", abs(masked.item() - loss.item()) > 1e-6)

    # a batch of one has no negatives
    single = info_nce(zd[:1], zp[:1], temperature=0.1)
    check("batch of 1 returns 0", single.item() == 0.0)

    # exact target ids from encoded sequences
    tgt = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
    ids = target_ids_from_batch(tgt)
    check("identical sequences share an id", ids[0].item() == ids[1].item())
    check("different sequences differ", ids[0].item() != ids[2].item())


# ------------------------------------------------------------ the no-op

def test_noop():
    print("\n--- no-op guarantee ---")
    try:
        from model import DeepDTAGen
    except Exception as e:
        check("import model", False, f"{type(e).__name__}: {e}")
        return

    # any tokenizer will do; it only sets the vocab size
    tok_path = None
    for p in ("data/kiba_tokenizer.pkl", "data/davis_tokenizer.pkl",
              "data/bindingdb_tokenizer.pkl"):
        try:
            with open(p, "rb") as fh:
                tokenizer = pickle.load(fh)
            tok_path = p
            break
        except FileNotFoundError:
            continue
    if tok_path is None:
        check("found a tokenizer", False, "no data/*_tokenizer.pkl")
        return
    print(f"       using {tok_path}")

    torch.manual_seed(1234)
    base = DeepDTAGen(tokenizer, con_weight=0.0)

    torch.manual_seed(1234)
    con = DeepDTAGen(tokenizer, con_weight=0.1)

    base_names = {n for n, _ in base.named_parameters()}
    con_names = {n for n, _ in con.named_parameters()}

    check("con_weight=0 creates no projection heads",
          base.proj_drug is None and base.proj_prot is None)
    check("con_weight>0 creates both heads",
          con.proj_drug is not None and con.proj_prot is not None)

    extra = con_names - base_names
    check("the only new parameters are the heads",
          all(n.startswith("proj_") for n in extra),
          f"{len(extra)} new tensors")

    # the important one: shared parameters must be bit-identical
    bd = dict(base.named_parameters())
    cd = dict(con.named_parameters())
    shared = sorted(base_names & con_names)
    mismatched = [n for n in shared
                  if not torch.equal(bd[n].detach(), cd[n].detach())]
    check("every shared parameter is bit-identical",
          not mismatched,
          f"{len(shared)} compared, {len(mismatched)} differ")
    if mismatched:
        print("         first few:", mismatched[:5])
        print("         -> the heads are shifting the RNG stream; they must")
        print("            be declared LAST in __init__.")

    n_base = sum(p.numel() for p in base.parameters())
    n_con = sum(p.numel() for p in con.parameters())
    print(f"       baseline {n_base:,} params; with heads {n_con:,} "
          f"(+{n_con - n_base:,})")


if __name__ == "__main__":
    test_info_nce()
    test_noop()

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED: {failures}")
        sys.exit(1)
    print("all checks passed")
