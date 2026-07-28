import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, accuracy_score
import argparse
import random

# --- 导入你的模块 ---
from dataloader import load_pmhc_dataset
from graph_cache_builder import GraphCacheBuilder
from dataset_graph import PMTHierDataset, collate_graph
from ABobo import PMT_HierGraph  # 确保文件名一致

# --- 路径设置 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
DATAPATH = os.path.join(os.path.dirname(PARENT_DIR), 'data')

# --- 参数配置 ---
def parameters_set():
    parser = argparse.ArgumentParser(description='PMT HierGraph 5-Fold Cross Validation')

    # 硬件与系统
    parser.add_argument('--gpu', type=int, default=0, help='GPU id (-1 for CPU)')
    parser.add_argument('--seed', type=int, default=20251124, help='Random seed')
    parser.add_argument('--num_workers', type=int, default=8, help='Dataloader workers')

    # 训练超参数
    parser.add_argument('--num_folds', type=int, default=5, help='Number of folds for CV')
    parser.add_argument('--epochs', type=int, default=150, help='Max training epochs per fold')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')

    # Loss 参数 (Focal Loss)
    parser.add_argument('--alpha', type=float, default=0.75, help='Focal Loss alpha')
    parser.add_argument('--gamma', type=float, default=2.0, help='Focal Loss gamma')

    # 模型架构参数
    parser.add_argument('--atom_in_dim', type=int, default=25)
    parser.add_argument('--atom_edge_dim', type=int, default=11)
    parser.add_argument('--atom_hidden', type=int, default=128)
    parser.add_argument('--top_hidden', type=int, default=128)
    parser.add_argument('--out_dim', type=int, default=2)

    # 路径参数
    parser.add_argument('--cache_root', type=str, default='./graph_cache')
    parser.add_argument('--save_dir', type=str, default='./saved_models/shuffle')
    parser.add_argument('--result_file', type=str, default='./saved_models/shuffle/HIGHPMTfoldX.txt')

    return parser.parse_args()

# --- 随机种子 ---
def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# --- 损失函数 ---
class WeightedFocalLoss(nn.Module):
    def __init__(self, device, alpha=.75, gamma=2):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = torch.tensor([alpha, 1 - alpha]).to(device)
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        targets = targets.type(torch.long)
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-BCE_loss)
        F_loss = at * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()

# --- 指标辅助 ---
def calculate_ppv_at_n(y_true, y_scores, n):
    if len(y_true) == 0 or n <= 0: return 0.0
    sorted_indices = np.argsort(y_scores)[::-1]
    n_actual = min(n, len(y_true))
    return np.sum(y_true[sorted_indices[:n_actual]]) / n_actual

# --- 早停控制器  ---
class EarlyStopper:
    def __init__(self, patience=50):
        self.patience = patience
        self.counter = 0
        self.best_score = -1.0
        self.best_metrics = {}
        self.best_epoch = 0
        self.best_state_dict = None
        self.early_stop = False

    def update(self, val_metrics, epoch, model):
        # 【核心修改】：以 AUC 和 AUPR 的平均值作为保存依据
        current_score = (val_metrics['auc'] + val_metrics['aupr']) / 2

        if current_score > self.best_score:
            self.best_score = current_score
            self.best_metrics = val_metrics
            self.best_epoch = epoch
            self.best_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            self.counter = 0
            return True, current_score
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False, current_score

# --- 数据加载 ---
def get_loader(args, data_type, fold_num, shuffle=False):
    print(f"[{data_type.upper()}] Loading data for Fold {fold_num}...")
    samples, unique_cdr3, unique_pep, unique_hla = load_pmhc_dataset(type=data_type, fold_num=fold_num, path=DATAPATH)

    if data_type in ['train', 'val']:
        fold_cache_dir = os.path.join(args.cache_root, f"shuffle/fold_{fold_num}", data_type)
    else:
        fold_cache_dir = os.path.join(args.cache_root, "shuffle/common", data_type)

    print(f"[{data_type.upper()}] Building/Loading graph cache at {fold_cache_dir}...")
    builder = GraphCacheBuilder(cache_dir=fold_cache_dir)
    graphs_cache = {
        "cdr3": builder.build_unique_graphs(unique_cdr3, "cdr3"),
        "pep": builder.build_unique_graphs(unique_pep, "pep"),
        "hla": builder.build_unique_graphs(unique_hla, "hla")
    }

    dataset = PMTHierDataset(samples, graphs_cache)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      collate_fn=lambda b: collate_graph(b, graphs_cache),
                      num_workers=args.num_workers)

# --- 训练 ---
def train_one_epoch(model, loader, optimizer, criterion, device, epoch, fold_num):
    model.train()
    total_loss = 0
    train_loop = tqdm(loader, desc=f"Fold {fold_num} Epoch {epoch} [Train]", unit="batch")

    for batch in train_loop:
        bottom_batch, sample_map, labels, lens, seq_dict = batch
        bottom_batch, labels = bottom_batch.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(bottom_batch, lens, sample_map, seq_dict)
        
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        train_loop.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(loader)

# --- 评估 ---
def evaluate(model, loader, criterion, device, desc="Evaluating"):
    model.eval()
    total_loss, all_labels, all_probs = 0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="batch"):
            bottom_batch, sample_map, labels, lens, seq_dict = batch
            bottom_batch, labels = bottom_batch.to(device), labels.to(device)
            logits = model(bottom_batch, lens, sample_map, seq_dict)
            if isinstance(logits, tuple): logits = logits[0]
            loss = criterion(logits, labels)
            total_loss += loss.item()
            all_probs.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true, y_prob = np.array(all_labels), np.array(all_probs)
    y_pred = (y_prob > 0.5).astype(int)
    metrics = {
        "loss": total_loss / len(loader),
        "auc": roc_auc_score(y_true, y_prob),
        "aupr": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "acc": accuracy_score(y_true, y_pred),
        "ppvn": calculate_ppv_at_n(y_true, y_prob, int(np.sum(y_true)))
    }
    return metrics

# --- 主函数 ---
def main():
    args = parameters_set()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if (args.gpu != -1 and torch.cuda.is_available()) else "cpu")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)

    with open(args.result_file, 'w', encoding='utf-8') as f:
        f.write("5-Fold Cross Validation Results\n")
        f.write(f"Parameters: {vars(args)}\n" + "-" * 80 + "\n")

    for fold_num in range(1, arg.num_folds+1):  
        print(f"\n{'=' * 50}\nStarting Fold {fold_num}/{args.num_folds}\n{'=' * 50}")

        train_loader = get_loader(args, "train", fold_num, shuffle=True)
        val_loader = get_loader(args, "val", fold_num, shuffle=False)

        model = PMT_HierGraph(args.atom_in_dim, args.atom_edge_dim, args.atom_hidden, args.top_hidden, args.out_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        criterion = WeightedFocalLoss(device=device, alpha=args.alpha, gamma=args.gamma)
        early_stopper = EarlyStopper(patience=args.patience)

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, fold_num)
            val_metrics = evaluate(model, val_loader, criterion, device, desc=f"Fold {fold_num} Val")

            print(f"Epoch {epoch} Validation Loss: {val_metrics['loss']:.4f}, "
                  f"AUC: {val_metrics['auc']:.4f}, AUPR: {val_metrics['aupr']:.4f}, "
                  f"F1: {val_metrics['f1']:.4f}, MCC: {val_metrics['mcc']:.4f}, "
                  f"Acc: {val_metrics['acc']:.4f}, Ppvn: {val_metrics['ppvn']:.4f}")

            improved, score = early_stopper.update(val_metrics, epoch, model)
            if improved:
                print(f"*** Fold {fold_num} Best Model Updated (Score: {score:.4f}) at Epoch {epoch} ***")

            if early_stopper.early_stop:
                print(f"Fold {fold_num} Early stopping triggered at epoch {epoch}")
                break

        # 保存与记录
        best_model_path = os.path.join(args.save_dir, f"ABobo_fold{fold_num}.pt")
        if early_stopper.best_state_dict:
            torch.save(early_stopper.best_state_dict, best_model_path)
            print(f"Saved Best Model for Fold {fold_num} to {best_model_path}")

        with open(args.result_file, 'a', encoding='utf-8') as f:
            f.write(f"Fold {fold_num} Best Validation Results (Epoch {early_stopper.best_epoch}):\n")
            for k in ["loss", "auc", "aupr", "f1", "mcc", "acc", "ppvn"]:
                f.write(f"  {k.upper()}: {early_stopper.best_metrics.get(k, 0.0):.6f}\n")
            f.write("-" * 50 + "\n")

        # 独立测试
        if os.path.exists(best_model_path):
            print(f"\nEvaluating Fold {fold_num} Best Model on Test Sets...")
            model.load_state_dict(torch.load(best_model_path, map_location=device))
            for t_type in ["test", "Covid19", "neo"]:
                try:
                    loader = get_loader(args, t_type, fold_num)
                    m = evaluate(model, loader, criterion, device, desc=f"Fold {fold_num} {t_type}")
                    res = (f"  [{t_type.upper()}] Loss: {m['loss']:.4f}, AUC: {m['auc']:.4f}, AUPR: {m['aupr']:.4f}, "
                           f"F1: {m['f1']:.4f}, MCC: {m['mcc']:.4f}, Acc: {m['acc']:.4f}, PPVN: {m['ppvn']:.4f}")
                    print(res)
                    with open(args.result_file, 'a', encoding='utf-8') as f: f.write(res + "\n")
                except Exception as e: print(f"Skipping {t_type}: {e}")
            with open(args.result_file, 'a', encoding='utf-8') as f: f.write("-" * 80 + "\n")

        del model, optimizer, train_loader, val_loader
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()