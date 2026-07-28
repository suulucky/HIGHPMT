import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

class PMTHierDataset(Dataset):
    def __init__(self, samples, graph_cache):
        self.samples = samples
        self.graph_cache = graph_cache

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_graph(batch, graph_cache):
    kinds = ['cdr3', 'pep', 'hla']
    samples_triplets = []
    labels = []

    for sample in batch:
        if isinstance(sample, (dict, tuple)) and len(sample) >= 4:
            cdr3, pep,_,hla, label = sample
        elif isinstance(sample, dict):
            cdr3 = sample.get('CDR3') or sample.get('cdr3')
            pep = sample.get('MT_pep') or sample.get('pep')
            hla = sample.get('Pseudo_sequence') or sample.get('hla')
            label = sample.get('Label') or sample.get('label')
        else:
            raise TypeError(f"Invalid sample type: {type(sample)}")
        samples_triplets.append((cdr3.strip().upper(), pep.strip().upper(), hla.strip().upper()))
        labels.append(label)

    local_dict = {k: {} for k in kinds}
    data_list = []
    local_counter = 0

    seq_lists = {'cdr3': [], 'pep': [], 'hla': []}

    for kind in kinds:
        seqs = []
        for triplet in samples_triplets:
            seq = triplet[kinds.index(kind)]
            if seq not in local_dict[kind]:
                local_dict[kind][seq] = local_counter
                data_list.append(graph_cache[kind][seq])
                local_counter += 1
                seqs.append(seq)
        seq_lists[kind] = seqs

    lens = {
        'num_cdr3': len(local_dict['cdr3']),
        'num_pep': len(local_dict['pep']),
        'num_hla': len(local_dict['hla'])
    }

    sample_map = []
    for (cdr3, pep, hla) in samples_triplets:
        c_idx = local_dict['cdr3'][cdr3]
        p_idx = local_dict['pep'][pep]
        h_idx = local_dict['hla'][hla]
        sample_map.append([c_idx, p_idx, h_idx])

    bottom_batch = Batch.from_data_list(data_list)
    labels = torch.tensor(labels, dtype=torch.long)

    # 新增：返回序列
    return bottom_batch, sample_map, labels, lens, seq_lists