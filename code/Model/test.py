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
from HIGHPMT import PMT_HierGraph

# --- 路径设置 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
DATAPATH = os.path.join(os.path.dirname(PARENT_DIR), 'data')

# --- 参数配置 ---
def parameters_set():
    parser = argparse.ArgumentParser(description='Evaluate 5-Fold Saved Models')

    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20251124)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=512)

    # 模型参数
    parser.add_argument('--num_folds', type=int, default=5, help='Number of folds for CV')
    parser.add_argument('--atom_in_dim', type=int, default=25)
    parser.add_argument('--atom_edge_dim', type=int, default=11)
    parser.add_argument('--atom_hidden', type=int, default=128)
    parser.add_argument('--top_hidden', type=int, default=128)
    parser.add_argument('--out_dim', type=int, default=2)

    # 路径
    parser.add_argument('--cache_root', type=str, default='./graph_cache')
    parser.add_argument('--save_dir', type=str, default='./saved_modles/shuffle')#可对应修改为ref
    parser.add_argument('--result_file', type=str, default='./saved_modles/shuffle/shuffle_eval.txt')#可对应修改为ref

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
        super().__init__()
        self.alpha = torch.tensor([alpha, 1-alpha]).to(device)
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        targets = targets.type(torch.long)
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-BCE_loss)
        F_loss = at * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

# --- 指标 ---
def calculate_ppv_at_n(y_true, y_scores, n):
    if len(y_true) == 0 or n <= 0:
        return 0.0
    sorted_indices = np.argsort(y_scores)[::-1]
    n_actual = min(n, len(y_true))
    return np.sum(y_true[sorted_indices[:n_actual]]) / n_actual

# --- 数据加载 ---
def get_loader(args, data_type, fold_num, shuffle=False):
    print(f"[{data_type.upper()}] Loading Fold {fold_num}...")
    samples, unique_cdr3, unique_pep, unique_hla = load_pmhc_dataset(type=data_type, fold_num=fold_num, path=DATAPATH)

    if data_type in ['train', 'val']:
        fold_cache_dir = os.path.join(args.cache_root, f"shuffle/fold_{fold_num}", data_type)
    else:
        fold_cache_dir = os.path.join(args.cache_root, "shuffle/common", data_type)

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

# --- 评估 ---
def evaluate(model, loader, criterion, device, desc="Evaluating"):
    model.eval()
    total_loss = 0.0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="batch"):
            bottom_batch, sample_map, labels, lens, seq_dict = batch
            bottom_batch, labels = bottom_batch.to(device), labels.to(device)
            logits = model(bottom_batch, lens, sample_map, seq_dict)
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

    fold_results = {
        "train": [], "val": [], "test": [], "Covid19": [], "neo": []
    }
    metric_names = ["loss", "auc", "aupr", "f1", "mcc", "acc", "ppvn"]

    # 文件头
    with open(args.result_file, 'w', encoding='utf-8') as f:
        f.write("5-Fold Evaluation on Saved Models (train/val/test/Covid19/neo)\n")
        f.write(f"Parameters: {vars(args)}\n")
        f.write("-" * 100 + "\n")

    for fold in range(1, 6):
        print(f"\n===== Fold {fold} =====")
        model_path = os.path.join(args.save_dir, f"HIGHPMT_fold{fold}.pt")
        model = PMT_HierGraph(args.atom_in_dim, args.atom_edge_dim, args.atom_hidden, args.top_hidden, args.out_dim).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        criterion = WeightedFocalLoss(device=device)

        # 正确数据集名称
        for split in ["train", "val", "test", "Covid19", "neo"]:
            loader = get_loader(args, split, fold)
            m = evaluate(model, loader, criterion, device, desc=f"Fold {fold} {split}")
            fold_results[split].append(m)

            line = (f"Fold {fold} [{split.upper()}] LOSS: {m['loss']:.8f}, AUC: {m['auc']:.8f}, AUPR: {m['aupr']:.8f}, "
                    f"F1: {m['f1']:.8f}, MCC: {m['mcc']:.8f}, ACC: {m['acc']:.8f}, PPVN: {m['ppvn']:.8f}")
            print(line)
            with open(args.result_file, 'a', encoding='utf-8') as f:
                f.write(line + "\n")

        with open(args.result_file, 'a', encoding='utf-8') as f:
            f.write("-" * 100 + "\n")
        torch.cuda.empty_cache()

    # ===================== 均值标准差 =====================
    with open(args.result_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 100 + "\n")
        f.write("5-Fold Mean (4 decimals) and Std (5 decimals) for each split\n\n")

    for split in ["train", "val", "test", "Covid19", "neo"]:
        metrics_list = fold_results[split]
        mean_dict = {m: np.mean([d[m] for d in metrics_list]) for m in metric_names}
        std_dict = {m: np.std([d[m] for d in metrics_list], ddof=1) for m in metric_names}

        lines = [
            f"[{split.upper()}] 5-Fold Statistics:",
            f" LOSS: MEAN = {mean_dict['loss']:.4f}, STD = {std_dict['loss']:.5f}",
            f"  AUC: MEAN = {mean_dict['auc']:.4f}, STD = {std_dict['auc']:.5f}",
            f" AUPR: MEAN = {mean_dict['aupr']:.4f}, STD = {std_dict['aupr']:.5f}",
            f"   F1: MEAN = {mean_dict['f1']:.4f}, STD = {std_dict['f1']:.5f}",
            f"  MCC: MEAN = {mean_dict['mcc']:.4f}, STD = {std_dict['mcc']:.5f}",
            f"  ACC: MEAN = {mean_dict['acc']:.4f}, STD = {std_dict['acc']:.5f}",
            f" PPVN: MEAN = {mean_dict['ppvn']:.4f}, STD = {std_dict['ppvn']:.5f}\n"
        ]
        for line in lines:
            print(line)
            with open(args.result_file, 'a', encoding='utf-8') as f:
                f.write(line + "\n")

if __name__ == "__main__":
    main()