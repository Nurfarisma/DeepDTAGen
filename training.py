import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from utils import *
from model import DeepDTAGen
from FetterGrad import FetterGrad

# torch >= 2.6 refuses to unpickle PyG Data objects by default, which stops
# TestbedDataset opening the authors' processed .pt files. No-op on torch 1.12
# (the pinned TC1 environment).
from torch_compat import allow_geometric_unpickling
allow_geometric_unpickling()

from negative_sampler import NegativeSampler, IndexedDataset

from tqdm import tqdm
import sys, os
import time
import pickle
import random

seed = 4221
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

if torch.cuda.is_available():
  generator = torch.Generator('cuda').manual_seed(seed)
else:
  generator = torch.Generator().manual_seed(seed)


"""Train the DeepDTAGen model using the specified data and hyperparameters."""

def train(model, device, train_loader, optimizer, mse_f, epoch, train_data, FLAGS,
          con_weight=0.0, max_steps=None, sampler=None, neg_k=1):
    model.train()
    con_loss = torch.zeros(())

    with tqdm(train_loader, desc=f"Epoch {epoch + 1}") as t:
        for i, data in enumerate(t):
            if max_steps is not None and i >= max_steps:
                break
            optimizer.zero_grad()
            batch = data.batch.to(device)
            data = data.to(device)

            # Binding-aware negatives, when a strategy is active. Without a
            # sampler the model falls back to in-batch negatives.
            neg_batch = neg_valid = None
            if sampler is not None and con_weight > 0:
                neg_idx, neg_valid = sampler.sample(
                    data.sample_idx.cpu().numpy(), k=neg_k)
                neg_batch = sampler.negative_batch(neg_idx).to(device)
                neg_valid = neg_valid.to(device)

            Pridection, new_drug, lm_loss, kl_loss, con_loss = model(
                data, neg_batch, neg_valid)

            mse_loss = mse_f(Pridection, data.y.view(-1, 1).float().to(device))

            train_ci = get_cindex(Pridection.cpu().detach().numpy(), data.y.view(-1, 1).float().cpu().detach().numpy())

            # FYP: the contrastive term joins the affinity task, so FetterGrad
            # still sees exactly two tasks. The branch (rather than adding
            # con_weight * con_loss unconditionally) keeps the con_weight=0
            # graph identical to the baseline's.
            if con_weight > 0:
                affinity_task = mse_loss + con_weight * con_loss
            else:
                affinity_task = mse_loss

            loss = kl_loss * 0.001 + affinity_task + lm_loss
            # loss.backward()
            # optimizer.step()

            losses = [loss, affinity_task]
            optimizer.ft_backward(losses)
            optimizer.step()
            postfix = dict(MSE=mse_loss.item(), Train_cindex=train_ci,
                           KL=kl_loss.item(), LM=lm_loss.item())
            if con_weight > 0:
                postfix["CON"] = con_loss.item()
                if neg_valid is not None:
                    postfix["valid"] = int(neg_valid.sum().item())
            t.set_postfix(**postfix)
        msg = (f"Epoch {epoch+1}, total loss={loss.item()}, MSE={mse_loss.item()}, "
               f"KL_loss={kl_loss.item()}, LM={lm_loss.item()}, CON={float(con_loss.detach()):.6f}")
        logging(msg, FLAGS)
    return model

def test(model, device, test_loader, dataset, FLAGS):
    """Test the DeepDTAGen model on the specified data and report the results.""" 
    print('Testing on {} samples...'.format(len(test_loader.dataset)))
    model.eval()
    total_true = torch.Tensor()
    total_predict = torch.Tensor()
    total_loss = 0 

    if dataset == "kiba":
        thresholds = [10.0, 10.50, 11.0, 11.50, 12.0, 12.50]
    else:
        thresholds = [5.0, 5.50, 6.0, 6.50, 7.0, 7.50, 8.0, 8.50]  

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):

            # No negatives at eval time: the contrastive term is a training
            # objective, and the test metrics are affinity-prediction only.
            Pridection, new_drug, lm_loss, kl_loss, con_loss = model(
                data.to(device))

            total_true = torch.cat((total_true, data.y.view(-1, 1).cpu()), 0)
            total_predict = torch.cat((total_predict, Pridection.cpu()), 0)   
            G = total_true.numpy().flatten()
            P = total_predict.numpy().flatten()
            mse_loss = mse(G, P)
            test_ci = get_cindex(G, P)      
            rm2 = get_rm2(G, P)   
            auc_values = []
            for t in thresholds:
                # utils.get_aupr(predictions, true_labels, threshold) does
                # its own binarisation. Upstream passed an already-binarised
                # G as `predictions`, P as `true_labels`, and no threshold.
                auc = get_aupr(P, G, t)
                auc_values.append(auc)
            loss = lm_loss + kl_loss
            total_loss += loss.item() * data.num_graphs
    return total_loss, mse_loss, test_ci, rm2, auc_values, G, P

def experiment(FLAGS, dataset, device, args=None):
    logging('Starting program', FLAGS)

    # Hyperparameters (overridable from the command line for dev runs)
    BATCH_SIZE = args.batch_size if args else 32
    LR = args.lr if args else 0.0002
    NUM_EPOCHS = args.epochs if args else 500

    # Print hyperparameters
    print(f"Dataset: {dataset}")
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LR}")
    print(f"Epochs: {NUM_EPOCHS}")

    # Log hyperparameters
    msg = f"Dataset {dataset}, Device {device}, batch size {BATCH_SIZE}, learning rate {LR}, epochs {NUM_EPOCHS}"
    logging(msg, FLAGS)

    # Load tokenizer (a dev subset reuses its parent dataset's tokenizer)
    tokenizer_name = (args.tokenizer if args and args.tokenizer else dataset)
    with open(f'data/{tokenizer_name}_tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)

    # Which processed .pt files to use. Defaults reproduce upstream behaviour;
    # --train-set / --test-set let a dev subset be swapped in.
    train_stem = (args.train_set if args and args.train_set else f"{dataset}_train")
    test_stem = (args.test_set if args and args.test_set else f"{dataset}_test")

    # Load processed data
    processed_data_file_train = f"data/processed/{train_stem}.pt"
    processed_data_file_test = f"data/processed/{test_stem}.pt"
    if not (os.path.isfile(processed_data_file_train) and os.path.isfile(processed_data_file_test)):
        print("Please run create_data.py to prepare data in PyTorch format!")
    else:
        train_data = TestbedDataset(root="data", dataset=train_stem)
        test_data = TestbedDataset(root="data", dataset=test_stem)

        # Binding-aware negative sampling (the FYP contribution).
        # --neg-strategy none keeps the naive in-batch negatives.
        sampler = None
        neg_strategy = (args.neg_strategy if args else "none")
        if neg_strategy != "none" and (args.con_weight if args else 0) > 0:
            sampler = NegativeSampler(
                train_data,
                strong=args.neg_strong, weak=args.neg_weak,
                strategy=neg_strategy, seed=seed)
            train_data = IndexedDataset(train_data)

        # Prepare PyTorch mini-batches
        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

        # Initialize model, optimizer, and loss function
        con_weight = args.con_weight if args else 0.0
        model = DeepDTAGen(tokenizer,
                           con_weight=con_weight,
                           con_dim=(args.con_dim if args else 128),
                           con_temp=(args.con_temp if args else 0.1),
                           con_mask_dup=(not args.no_mask_dup) if args else True
                           ).to(device)
        optimizer = FetterGrad(optim.Adam(model.parameters(), lr=LR))
        mse_f = nn.MSELoss()

        msg = (f"con_weight={con_weight}, neg_strategy={neg_strategy}, "
               f"neg_k={args.neg_k if args else 1}, "
               f"con_dim={args.con_dim if args else 128}, "
               f"con_temp={args.con_temp if args else 0.1}, "
               f"train_set={train_stem}, test_set={test_stem}")
        print(msg)
        logging(msg, FLAGS)

        # Train model
        # ------------------------------------------------------------------
        # Re-seed AFTER the model is built, before training starts.
        #
        # Constructing the projection heads consumes RNG draws, so a
        # con_weight>0 run would otherwise enter the training loop with the
        # random stream in a different state than a con_weight=0 run: a
        # different shuffle order, different dropout masks, different epsilon
        # in reparameterize. The runs would then differ for reasons that have
        # nothing to do with the contrastive loss, and no comparison between
        # conditions would be clean.
        #
        # Re-seeding here aligns the data order and the noise across every
        # condition, so differences come from the method and nothing else.
        # ------------------------------------------------------------------
        if args is None or not args.no_reseed:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            logging(f"re-seeded with {seed} after model construction", FLAGS)

        best_mse = float('inf')
        # G and P are only produced by the eval branch. Upstream assumed it
        # always runs (500 epochs, eval every 20); a short dev run never
        # reaches it, so initialise them and guard the save below.
        G = P = None
        eval_every = args.eval_every if args else 20
        for epoch in range(NUM_EPOCHS):
            model = train(model, device, train_loader, optimizer, mse_f, epoch,
                          train_data, FLAGS, con_weight=con_weight,
                          max_steps=(args.max_steps if args else None),
                          sampler=sampler,
                          neg_k=(args.neg_k if args else 1))

            if (epoch + 1) % eval_every == 0:
                # Test model
                total_loss, mse_loss, test_ci, rm2, auc_values, G, P = test(model, device, test_loader, dataset, FLAGS)
                run_tag = (args.run_name if args and args.run_name else dataset)
                filename = f"saved_models/deepdtagen_model_{run_tag}.pth"
                if mse_loss < best_mse:
                    best_mse = mse_loss
                    torch.save(model.state_dict(), filename)
                    print('model saved')

                print(f"MSE: {mse_loss.item():.4f}")
                print(f"CI: {test_ci:.4f}")
                print(f"RM2: {rm2:.4f}")
                print(f"AUCs: {', '.join([f'{auc:.4f}' for auc in auc_values])}")

        # Save estimated and true labels
        run_tag = (args.run_name if args and args.run_name else dataset)
        folder_path = "Affinities/"
        if P is not None and G is not None:
            np.savetxt(folder_path + f"estimated_labels_{run_tag}.txt", P)
            np.savetxt(folder_path + f"true_labels_{run_tag}.txt", G)
        else:
            print("no evaluation ran, so no labels to save "
                  "(use --eval-every 1 on short runs)")

        logging('Program finished', FLAGS)


def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Train DeepDTAGen, optionally with a contrastive term.")
    p.add_argument("dataset_idx", nargs="?", type=int, default=1,
                   help="0=davis 1=kiba 2=bindingdb (default kiba)")
    p.add_argument("gpu", nargs="?", type=int, default=None,
                   help="cuda device index")

    # contrastive
    p.add_argument("--con_weight", type=float, default=0.0,
                   help="lambda on the contrastive term. 0.0 = baseline.")
    p.add_argument("--con_dim", type=int, default=128,
                   help="projection head output dimension")
    p.add_argument("--con_temp", type=float, default=0.1,
                   help="InfoNCE temperature")
    p.add_argument("--neg-strategy", default="none",
                   choices=["none", "within_target", "random_unobs",
                            "random_safe"],
                   help="how to build negatives. 'none' = in-batch "
                        "negatives (the naive baseline).")
    p.add_argument("--neg-k", type=int, default=1,
                   help="negatives per anchor")
    p.add_argument("--neg-strong", type=float, default=12.1,
                   help="affinity at or above this is a strong binder")
    p.add_argument("--neg-weak", type=float, default=11.2,
                   help="affinity at or below this is a weak binder")
    p.add_argument("--no-mask-dup", action="store_true",
                   help="do NOT mask same-target rows out of in-batch "
                        "negatives (less correct, matches naive baselines)")

    # dev-run conveniences
    p.add_argument("--train-set", default=None,
                   help="processed dataset stem, e.g. kiba_dev")
    p.add_argument("--test-set", default=None)
    p.add_argument("--tokenizer", default=None,
                   help="tokenizer stem if different from the dataset")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=None,
                   help="stop each epoch after N batches (debugging)")
    p.add_argument("--run-name", default=None,
                   help="tag for checkpoints and output files")
    p.add_argument("--no-reseed", action="store_true",
                   help="do NOT re-seed after building the model. Leave this "
                        "off: re-seeding is what makes runs at different "
                        "con_weight comparable.")
    return p.parse_args()


if __name__ == "__main__":

    args = parse_args()

    datasets = ['davis', 'kiba', 'bindingdb']
    dataset = datasets[args.dataset_idx]

    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(f"cuda:{args.gpu}"
                          if args.gpu is not None and torch.cuda.is_available()
                          else default_device)

    FLAGS = lambda: None
    FLAGS.log_dir = 'logs'
    FLAGS.dataset_name = f'dataset_{args.run_name or dataset}_{int(time.time())}'

    os.makedirs(FLAGS.log_dir, exist_ok=True)
    os.makedirs('Affinities', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)

    experiment(FLAGS, dataset, device, args)
