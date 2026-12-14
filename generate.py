import argparse
import pickle
from pathlib import Path
import pandas as pd
from rdkit import RDLogger, Chem
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from model import DeepDTAGen
from utils import *
import torch

# torch >= 2.6 refuses to unpickle PyG Data objects by default.
from torch_compat import allow_geometric_unpickling
allow_geometric_unpickling()

RDLogger.DisableLog('rdApp.*')


def load_model(model_path, tokenizer_path, con_weight=0.0):
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)

    # con_weight only decides whether the projection heads exist. They play
    # no part in generation, but building the model to match the checkpoint
    # keeps load_state_dict quiet about unexpected keys.
    model = DeepDTAGen(tokenizer, con_weight=con_weight)
    states = torch.load(model_path, map_location='cpu')
    result = model.load_state_dict(states, strict=False)
    if result.missing_keys:
        print(f"missing keys: {len(result.missing_keys)} "
              f"(e.g. {result.missing_keys[:3]})")
    if result.unexpected_keys:
        print(f"unexpected keys: {len(result.unexpected_keys)} "
              f"(e.g. {result.unexpected_keys[:3]})")
    return model, tokenizer


def format_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def reference_smiles(tokenizer, data):
    """Decode target_seq back to the true SMILES for this sample.

    target_seq is the tokenised ground-truth drug, so this gives the
    reference set that novelty should actually be measured against --
    generation_eveluation.py looks for a 'target_smiles' column and
    otherwise reports novelty of 1.00 by default, which is meaningless.
    """
    try:
        text = tokenizer.get_text(data.target_seq)
        return text[0] if isinstance(text, (list, tuple)) else text
    except Exception:
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=str, default='kiba', nargs='?',
                        help='dataset name, used for default paths')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'])
    parser.add_argument('--model', type=str, default=None,
                        help='checkpoint path (default: '
                             'saved_models/deepdtagen_model_<dataset>.pth)')
    parser.add_argument('--data-stem', type=str, default=None,
                        help='processed dataset stem, e.g. kiba_dev')
    parser.add_argument('--tokenizer', type=str, default=None,
                        help='tokenizer stem if different from the dataset')
    parser.add_argument('--limit', type=int, default=None,
                        help='stop after N samples (dev runs)')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--con_weight', type=float, default=0.0,
                        help='must match the checkpoint, else the projection '
                             'head weights are reported as unexpected')
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    dataset = args.dataset
    device = args.device
    stem = args.data_stem or f"{dataset}_test"
    tok_stem = args.tokenizer or dataset
    model_path = args.model or f"saved_models/deepdtagen_model_{dataset}.pth"
    tokenizer_path = f"data/{tok_stem}_tokenizer.pkl"

    if not Path(model_path).exists():
        raise SystemExit(
            f"no checkpoint at {model_path}\n"
            f"train one first, e.g.\n"
            f"  python training.py --train-set {stem} --test-set {stem} "
            f"--tokenizer {tok_stem} --epochs 1 --eval-every 1 "
            f"--run-name devgen")

    test_data = TestbedDataset(root="data", dataset=stem)
    test_loader = DataLoader(test_data, batch_size=args.batch_size,
                             shuffle=False)
    model, tokenizer = load_model(model_path, tokenizer_path, args.con_weight)

    model.eval()
    model.to(device)

    n_total = len(test_data) if args.limit is None else min(args.limit,
                                                            len(test_data))
    print(f"generating for {n_total:,} samples from {stem}")

    rows = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader, total=n_total)):
            if args.limit is not None and i >= args.limit:
                break
            data = data.to(device)

            generated = tokenizer.get_text(model.generate(data))
            if isinstance(generated, str):
                generated = [generated]

            cleaned = [format_smiles(s) for s in generated]
            cleaned = [s for s in cleaned if s]

            rows.append({
                "index": i,
                "affinity": float(data.y.view(-1)[0].cpu()),
                "target_smiles": reference_smiles(tokenizer, data),
                "Generated_SMILES": cleaned[0] if cleaned else None,
                "raw_output": generated[0] if generated else None,
            })

    out_df = pd.DataFrame(rows)
    output_path = Path(args.out or f"{dataset}_generated.csv")
    out_df.to_csv(output_path, index=False)

    n_valid = out_df["Generated_SMILES"].notna().sum()
    print(f"\n{n_valid}/{len(out_df)} parsed as valid SMILES "
          f"({n_valid / max(len(out_df), 1):.1%})")
    print(f"saved to {output_path}")
    if n_valid == 0:
        print("\nnone parsed. On a barely-trained model that is expected -- "
              "check raw_output to confirm the decoder is emitting tokens "
              "at all rather than padding.")
