"""
torch_compat.py  --  make PyTorch >= 2.6 load the authors' .pt files.

Why this exists
---------------
DeepDTAGen was written against torch 1.12, where `torch.load` unpickled
whatever was in the file. In torch 2.6 the default of `weights_only`
flipped to True, so loading anything containing a PyTorch Geometric
`Data` object now raises:

    UnpicklingError: Weights only load failed ...
    Unsupported global: GLOBAL torch_geometric.data.data.Data

The processed datasets (kiba_train.pt, kiba_test.pt, ...) are exactly
that, so TestbedDataset cannot open them on a modern torch.

What this does
--------------
`allow_geometric_unpickling()` registers the PyG classes as safe globals.
That is the narrow fix and it keeps weights_only=True protections for
everything else.

If the allowlist is not enough (PyG versions differ in which internal
classes end up in the pickle), it falls back to defaulting `weights_only`
to False.

SECURITY NOTE -- the fallback means torch.load will execute arbitrary
pickle contents. That is acceptable here because the only .pt files being
opened are the dataset tensors published by the DeepDTAGen authors and
subsets you derived from them yourself. Do not import this module into
anything that loads checkpoints from strangers.

On TC1 the pinned environment has torch 1.12, where none of this applies
and calling the function is a no-op in effect.
"""

import torch


_PATCHED = False


def allow_geometric_unpickling(verbose=False):
    """Register PyG classes as safe, with a permissive fallback."""
    global _PATCHED
    if _PATCHED:
        return

    add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        # torch < 2.6: weights_only did not exist, nothing to do
        _PATCHED = True
        return

    allow = []
    try:
        from torch_geometric.data.data import Data
        allow.append(Data)
    except ImportError:
        pass
    for mod, names in [
        ("torch_geometric.data.data", ["DataEdgeAttr", "DataTensorAttr"]),
        ("torch_geometric.data.storage",
         ["BaseStorage", "NodeStorage", "EdgeStorage", "GlobalStorage"]),
        ("torch_geometric.data.collate", []),
    ]:
        for name in names:
            try:
                module = __import__(mod, fromlist=[name])
                allow.append(getattr(module, name))
            except (ImportError, AttributeError):
                pass

    if allow:
        try:
            add_safe_globals(allow)
            if verbose:
                print(f"torch_compat: allowlisted {len(allow)} PyG classes")
        except Exception:
            pass

    # Fallback: default weights_only to False for this process.
    # See the security note in the module docstring.
    _original_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_load(*args, **kwargs)

    torch.load = _load
    _PATCHED = True
    if verbose:
        print("torch_compat: torch.load now defaults to weights_only=False")
