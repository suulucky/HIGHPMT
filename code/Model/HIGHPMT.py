import torch
import torch.nn as nn
import torch.nn.functional as F
import peptides
import torch_scatter
from torch_geometric.nn import (
    GATv2Conv, HeteroConv, BatchNorm,
    MessagePassing, global_add_pool, global_max_pool, LayerNorm,
    AttentionalAggregation
)
import torch_geometric.nn.dense.linear as pyg_linear

# ===========================================================
# 1. 物理关系编码
# ===========================================================
class PhysicoRelationEncoder(nn.Module):
    def __init__(self, global_dim=7, hidden_dim=128):
        super().__init__()
        self.input_norm = nn.LayerNorm(global_dim)
        self.encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
    def forward(self, diff_vec):
        return self.encoder(self.input_norm(diff_vec))


# ===========================================================
# 2. 底图（替换成 BT109 的 BottomGCN = 107 风格）
# ===========================================================
class EdgeGCNLayer(MessagePassing):
    def __init__(self, hidden_dim, edge_dim):
        super().__init__(aggr='add')
        self.msg_fc = pyg_linear.Linear(hidden_dim + edge_dim, hidden_dim)
        self.up_fc = pyg_linear.Linear(2 * hidden_dim, hidden_dim)
        self.bn = BatchNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.bn(F.relu(out))

    def message(self, x_j, edge_attr):
        return F.leaky_relu(self.msg_fc(torch.cat([x_j, edge_attr], dim=-1)), 0.1)

    def update(self, aggr_out, x):
        return F.leaky_relu(self.up_fc(torch.cat([aggr_out, x], dim=-1)), 0.1)


class BottomGCN(nn.Module):
    """
    来自 107/109 的改进版 BottomGCN（带全局 s 状态 + 多头 x↔s 注意力）
    """
    def __init__(self, in_dim=25, edge_dim=11, hidden_dim=128, depth=3, heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.heads = heads

        self.input_proj = pyg_linear.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            EdgeGCNLayer(hidden_dim, edge_dim) for _ in range(depth)
        ])

        # x->s 多头注意力
        self.vatt_w = nn.ModuleList([
            pyg_linear.Linear(hidden_dim, hidden_dim) for _ in range(heads)
        ])
        self.satt_w = nn.ModuleList([
            pyg_linear.Linear(hidden_dim, hidden_dim) for _ in range(heads)
        ])
        self.att_w = nn.ModuleList([
            pyg_linear.Linear(hidden_dim, 1) for _ in range(heads)
        ])
        self.x_to_s_w = pyg_linear.Linear(heads * hidden_dim, hidden_dim)

        # s 自更新 & s->x
        self.s_w = pyg_linear.Linear(hidden_dim, hidden_dim)
        self.s_to_x_w = pyg_linear.Linear(hidden_dim, hidden_dim)

        # 门控
        self.gate11 = pyg_linear.Linear(hidden_dim, hidden_dim)
        self.gate12 = pyg_linear.Linear(hidden_dim, hidden_dim)
        self.gate21 = pyg_linear.Linear(hidden_dim, hidden_dim)
        self.gate22 = pyg_linear.Linear(hidden_dim, hidden_dim)

        self.s_bn = BatchNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        x = F.leaky_relu(self.input_proj(x), 0.1)
        s = global_add_pool(x, batch)

        for l in range(self.depth):
            x_u = self.layers[l](x, edge_index, edge_attr)

            # update s
            s_u = torch.tanh(self.s_w(s))
            s_to_x = torch.tanh(self.s_to_x_w(s))
            s_to_x_ex = s_to_x[batch]

            s_ex = s[batch]
            heads_out = []
            for k in range(self.heads):
                b = torch.tanh(self.vatt_w[k](x)) * torch.tanh(self.satt_w[k](s_ex))
                att = self.att_w[k](b)
                soft_att = torch_scatter.scatter_softmax(att, batch, dim=0)
                heads_out.append(global_add_pool(x * soft_att, batch))

            x_to_s = torch.cat(heads_out, dim=1)
            x_to_s = torch.tanh(self.x_to_s_w(x_to_s))

            g1 = torch.sigmoid(self.gate11(x_to_s) + self.gate12(s_u))
            s_new = g1 * x_to_s + (1 - g1) * s_u

            # update x
            g2 = torch.sigmoid(self.gate21(s_to_x_ex) + self.gate22(x_u))
            x_new = g2 * s_to_x_ex + (1 - g2) * x_u

            x, s = x_new, s_new

        return self.s_bn(s)


# ===========================================================
# 3. 序列编码
# ===========================================================
class BiGRUEncoder(nn.Module):
    def __init__(self, vocab_size=21, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, embed_dim // 2, bidirectional=True, batch_first=True, num_layers=2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, seq_toks, lns, max_len):
        x = self.embedding(seq_toks)
        x, _ = self.gru(x)
        mask = torch.arange(max_len, device=lns.device).unsqueeze(0) >= lns.unsqueeze(1)
        m = (~mask).unsqueeze(-1).float()
        x_pool = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.norm(x_pool)


# ===========================================================
# 4. 顶层异构图 KHopGNN
# ===========================================================
class KHopGNN(nn.Module):
    def __init__(self, hidden_dim, k=2):
        super().__init__()
        self.k = k
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        h_dim = hidden_dim // 4
        for _ in range(k):
            conv = HeteroConv({
                ('cdr3', 'cp', 'pep'): GATv2Conv(hidden_dim, h_dim, heads=4, edge_dim=hidden_dim, add_self_loops=False),
                ('pep', 'pc', 'cdr3'): GATv2Conv(hidden_dim, h_dim, heads=4, edge_dim=hidden_dim, add_self_loops=False),
                ('pep', 'ph', 'hla'): GATv2Conv(hidden_dim, h_dim, heads=4, edge_dim=hidden_dim, add_self_loops=False),
                ('hla', 'hp', 'pep'): GATv2Conv(hidden_dim, h_dim, heads=4, edge_dim=hidden_dim, add_self_loops=False),
            }, aggr='sum')
            self.convs.append(conv)
            self.norms.append(nn.ModuleDict({nt: LayerNorm(hidden_dim) for nt in ['cdr3', 'pep', 'hla']}))

        self.jk_gate = nn.ModuleDict({nt: nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for nt in ['cdr3', 'pep', 'hla']})

    def forward(self, x_dict, edge_dict, edge_attr_dict):
        k_states = [{nt: x.clone() for nt, x in x_dict.items()}]
        for i in range(self.k):
            prev = k_states[-1]
            out = self.convs[i](prev, edge_dict, edge_attr_dict=edge_attr_dict)
            new_s = {nt: self.norms[i][nt](out[nt] + prev[nt]) for nt in out}
            k_states.append(new_s)

        out_final = {}
        for nt in ['cdr3', 'pep', 'hla']:
            k0 = k_states[0][nt]
            k12 = torch.stack([s[nt] for s in k_states[1:]], dim=0).mean(dim=0)
            alpha = self.jk_gate[nt](k0)
            out_final[nt] = alpha * k0 + (1 - alpha) * k12
        return out_final


# ===========================================================
# 5. 主模型
# ===========================================================
class PMT_HierGraph(nn.Module):
    def __init__(self, atom_in_dim=25, atom_edge_dim=11, atom_hidden=128, top_hidden=128, out_dim=2):
        super().__init__()
        self.bottom = BottomGCN(atom_in_dim, atom_edge_dim, atom_hidden)
        self.rel_encoder = PhysicoRelationEncoder(7, top_hidden)
        self.seq_enc = BiGRUEncoder(21, top_hidden)
        self.proj = nn.Linear(atom_hidden, top_hidden)
        self.gnn = KHopGNN(top_hidden, k=2)

        self.classifier = nn.Sequential(
            nn.Linear(12 * top_hidden, top_hidden * 2),
            nn.BatchNorm1d(top_hidden * 2), nn.LeakyReLU(),
            nn.Dropout(0.4), nn.Linear(top_hidden * 2, out_dim)
        )

        self.aa = {a: i + 1 for i, a in enumerate('ACDEFGHIKLMNPQRSTVWY')}
        self.register_buffer('aa_props', self._precompute_aa_properties())

    
    def _precompute_aa_properties(self):
        props = torch.zeros(21, 7)
        hydro_table = peptides.tables.HYDROPHOBICITY["KyteDoolittle"]
        for char, idx in self.aa.items():
            p = peptides.Peptide(char)
            props[idx] = torch.tensor([
                p.isoelectric_point(), p.instability_index(), p.aliphatic_index(),
                p.boman(), p.hydrophobic_moment(), p.molecular_weight(),
                p.auto_correlation(table=hydro_table, lag=1)
            ])
        return props

    def _get_batch_physico(self, seq_list, max_len, device):
        ids = [[self.aa[c] for c in x if c in self.aa] for x in seq_list]
        toks = torch.tensor([x[:max_len] + [0]*(max_len-len(x)) for x in ids], device=device)
        batch_props = self.aa_props[toks]
        return torch.mean(batch_props, dim=1)

    def _get_v(self, s, ml, device):
        ids = [[self.aa[c] for c in x if c in self.aa] for x in s]
        toks = torch.tensor([x[:ml] + [0]*(ml-len(x)) for x in ids], device=device)
        lns = torch.tensor([min(len(x), ml) for x in ids], device=device)
        return self.seq_enc(toks, lns, ml)

    def _build_edges(self, sm, nc, np, nh, dev):
        s_cp, d_cp, s_ph, d_ph = [], [], [], []
        for c, p, h in sm:
            s_cp.append(c); d_cp.append(p - nc)
            s_ph.append(p - nc); d_ph.append(h - nc - np)
        def ei(s, d): return torch.tensor([s, d], dtype=torch.long, device=dev)
        return {('cdr3', 'cp', 'pep'): ei(s_cp, d_cp), ('pep', 'pc', 'cdr3'): ei(d_cp, s_cp),
                ('pep', 'ph', 'hla'): ei(s_ph, d_ph), ('hla', 'hp', 'pep'): ei(d_ph, s_ph)}

    def forward(self, bottom_batch, lens, sample_map, seqs):
        device = bottom_batch.x.device

        # 1 理化关系
        p_c_all = self._get_batch_physico(seqs['cdr3'], 30, device)
        p_p_all = self._get_batch_physico(seqs['pep'], 15, device)
        p_h_all = self._get_batch_physico(seqs['hla'], 34, device)

        c_idx = [m[0] for m in sample_map]
        p_idx = [m[1] - lens['num_cdr3'] for m in sample_map]
        h_idx = [m[2] - lens['num_cdr3'] - lens['num_pep'] for m in sample_map]

        diff_cp = torch.abs(p_c_all[c_idx] - p_p_all[p_idx])
        diff_ph = torch.abs(p_p_all[p_idx] - p_h_all[h_idx])

        attr_cp = self.rel_encoder(diff_cp)
        attr_ph = self.rel_encoder(diff_ph)

        edge_attr_dict = {
            ('cdr3', 'cp', 'pep'): attr_cp, ('pep', 'pc', 'cdr3'): attr_cp,
            ('pep', 'ph', 'hla'): attr_ph, ('hla', 'hp', 'pep'): attr_ph,
        }

        # 2 图分支（新底图 + 原顶图）
        graph_emb = self.bottom(bottom_batch.x, bottom_batch.edge_index, bottom_batch.edge_attr, bottom_batch.batch)
        graph_x = self.proj(graph_emb)

        n_c, n_p, n_h = lens['num_cdr3'], lens['num_pep'], lens['num_hla']
        x_dict = {'cdr3': graph_x[:n_c], 'pep': graph_x[n_c:n_p+n_c], 'hla': graph_x[n_p+n_c:]}

        edge_dict = self._build_edges(sample_map, n_c, n_p, n_h, device)
        out_g = self.gnn(x_dict, edge_dict, edge_attr_dict)

        # 3 序列
        c_s = self._get_v(seqs['cdr3'], 30, device)
        p_s = self._get_v(seqs['pep'], 15, device)
        h_s = self._get_v(seqs['hla'], 34, device)

        cs, ps, hs = c_s[c_idx], p_s[p_idx], h_s[h_idx]
        seq_feat = torch.cat([
            cs, ps, hs, cs * ps, cs * hs, ps * hs,
            torch.abs(cs - ps), torch.abs(cs - hs), torch.abs(ps - hs)
        ], dim=1)

        graph_feat = torch.cat([out_g['cdr3'][c_idx], out_g['pep'][p_idx], out_g['hla'][h_idx]], dim=1)

        return self.classifier(torch.cat([graph_feat, seq_feat], dim=1))