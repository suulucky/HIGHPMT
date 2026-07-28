# graph_cache_builder.py
import os
import torch
from rdkit import Chem
from tqdm import tqdm
from featurizer import MolGraphConvFeaturizer
from torch_geometric import data as DATA
import copy
from torch_geometric.utils import subgraph

def augmentation(graph):
    aug_graph = copy.deepcopy(graph)
    prob = torch.rand(aug_graph.num_nodes)
    mask = prob > 0.05
    edge_index, edge_attr = subgraph(mask, aug_graph.edge_index, aug_graph.edge_attr, relabel_nodes=True)
    aug_graph.x = aug_graph.x[mask, :]
    aug_graph.edge_index = edge_index
    aug_graph.edge_attr = edge_attr
    return aug_graph

def generateGraph(seq):
    featurizer = MolGraphConvFeaturizer(use_edges=True)
    seq_chem = Chem.MolFromSequence(seq)
    seq_feature = featurizer._featurize(seq_chem)
    feature, edge_index, edge_feature = seq_feature.node_features, seq_feature.edge_index, seq_feature.edge_features
    graph = DATA.Data(x=torch.Tensor(feature), edge_index=torch.LongTensor(edge_index),
                      edge_attr=torch.Tensor(edge_feature))
    return graph

class GraphCacheBuilder:
    """
    用 PMT_DataSet 的 generateGraph() 一次性构建 unique GraphData
    """

    def __init__(self, cache_dir="./graph_cache",aug=False):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        # 不传path，因为只是用generateGraph函数
        self.aug=aug


    def _cache_path(self, kind):
        return os.path.join(self.cache_dir, f"{kind}_graphs.pt")

    def build_unique_graphs(self, seq_list, kind):
        """
        对 unique 序列构建底层原子图并缓存。
        """
        cache_path = self._cache_path(kind)
        graphs = {}

        if os.path.exists(cache_path):
            print(f"[INFO] 发现已有缓存：{cache_path}，尝试加载...")
            graphs = torch.load(cache_path)
            print(f"[INFO] 已有 {len(graphs)} 条缓存图")
        else:
            for seq in tqdm(seq_list, desc=f"Building {kind} graphs"):
                seq = seq.strip().upper()
                if seq not in graphs:
                    try:
                        g = generateGraph(seq)
                        if self.aug:
                            g = augmentation(g)
                        graphs[seq] = g
                    except Exception as e:
                        print(f"[WARN] 构建 {kind} 图失败: {seq}, 错误: {e}")

            torch.save(graphs, cache_path)
        print(f"[INFO] 已保存 {len(graphs)} 条 {kind} 图至 {cache_path}")
        return graphs


    def load_all_cached(self):
        """
        加载所有类型的缓存图（cdr3/pep/hla）
        """
        cache_graph = {}
        for kind in ["cdr3", "pep", "hla"]:
            path = self._cache_path(kind)
            if os.path.exists(path):
                cache_graph[kind] = torch.load(path)
                print(f"[INFO] 加载 {kind} 图缓存，共 {len(cache_graph[kind])} 条")
        return cache_graph
