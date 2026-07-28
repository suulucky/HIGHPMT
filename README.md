# HIGHPMT
HIGHPMT is a hierarchical multi-view learning framework that integrates atomic structures, molecular interactions, and sequence semantics to accurately predict TCR-pMHC binding specificity.
# Dependencies
HIGHPMT is writen in Python (python 3.8) based on Pytorch. The required software dependencies are listed below:
```
torch==2.3.0+cu121
torch_geometric==2.4.0
torch_scatter==2.1.2+pt23cu121
torch_sparse==0.6.18+pt23cu121

deepchem==2.5.0
rdkit
peptides==0.5.0

numpy==1.26.4
pandas
scikit-learn==1.8.0
scipy==1.16.3

tqdm
```

# Data
All training and testing data are deposited in the Zenodo repository and can be accessed at https://zenodo.org/records/21644251.
The preprocessing steps for the original data of each dataset can be found in the "Data preprocessing" section of the supplementary materials of the article.
# Usage of HIGHPMT

Please create a ./data directory in the project root, ensuring it is at the same hierarchical level as the ./code directory. Then, place the datasets downloaded from Zenodo into the ./data directory.
Training HIGHPMT with the fundamental dataset (./data/Base) under the random shuffling sampling strategy:
```
python train.py
```
Training HIGHPMT with the fundamental dataset (./data/Base) under the reference TCR sampling strategy:
```
python train2.py
```
Testing HIGHPMT on three external test sets (the test, Covid19, and neo files located in the ./data directory).
```
python test.py
```

## Hyperparameter Settings
| Module | Hyperparameter | Value |
| ---- | ---- | ---- |
| Bottom-level graph network | Atom feature dimension | 25 |
| | Bond feature dimension | 11 |
| | Hidden dimension | 128 |
| | Graph propagation layers | 3 |
| | Attention heads | 4 |
| Sequence encoder | Embedding dimension | 128 |
| | BiGRU layers | 2 |
| Relation encoder | Physicochemical feature dimension | 7 |
| | Hidden dimension | 128 |
| Top-level heterogeneous graph network | Hidden dimension | 128 |
| | GNN propagation hops (K) | 2 |
| | GATv2 attention heads | 4 |
| Classifier | Dropout rate | 0.4 |
| | Output dimension | 2 |
| Training parameters | Optimizer | AdamW |
| | Learning rate | 1e-3 |
| | Weight decay | 1e-4 |
| | Batch size | 512 |
| | Maximum epochs | 150 |
| | Early stopping patience | 10 |
| Loss function | Focal loss α | 0.75 |
| | Focal loss γ | 2.0 |

# Note
Please ensure that the file extraction paths in the code match your local file storage paths. If they are inconsistent, you can update them in train/train2.py and dataloder/dataloder2.py.


