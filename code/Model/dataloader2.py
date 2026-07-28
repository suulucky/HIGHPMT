# data_loader.py
import pandas as pd
import os

def load_pmhc_dataset(type="train",fold_num=1,path="data/",pseudo_noexist=True):
    """    
        #df = pd.read_csv(os.path.join(path, f'heterograph/{type}_data.csv'),header=0)  
    if type=="train" or type=="val":
        df = pd.read_csv(os.path.join(path, f'PISTE/reftcr_5X/PISTE_{type}_all_fold{fold_num}.csv'), header=0)
        #PISTE/shuffle_5X/PISTE_{type}_all_fold{fold_num}.csv
    elif type=="Covid19":
        df = pd.read_csv(os.path.join(path, f'Covid19/Covid19_reftcr.csv'), header=0)
        #f'Covid19/Covid19_shuffle.csv'
    elif type == "test":
        df = pd.read_csv(os.path.join(path, f'test/test_reftcr.csv'), header=0)
        #f'test/test_shuffle.csv'
    elif type == "neo":
        df = pd.read_csv(os.path.join(path, f'neo/neo_reftcr.csv'), header=0)
        #f'neo/neo_shuffle.csv'
    df = df.rename(columns={
        'CDR3': 'CDR3', 'pep': 'MT_pep', 'HLA_sequence': 'Pseudo_sequence',
        'label': 'Label'
    })

         #df = pd.read_csv(os.path.join(path, f'heterograph/{type}_data.csv'),header=0)  
    if type=="train" or type=="val":
        df = pd.read_csv(os.path.join(path, f'PISTE/shuffle_5X/PISTE_{type}_all_fold{fold_num}.csv'), header=0)
        #PISTE/shuffle_5X/PISTE_{type}_all_fold{fold_num}.csv
    elif type=="Covid19":
        df = pd.read_csv(os.path.join(path, f'Covid19/Covid19_shuffle.csv'), header=0)
        #f'Covid19/Covid19_shuffle.csv'
    elif type == "test":
        df = pd.read_csv(os.path.join(path, f'test/test_shuffle.csv'), header=0)
        #f'test/test_shuffle.csv'
    elif type == "neo":
        df = pd.read_csv(os.path.join(path, f'neo/neo_shuffle.csv'), header=0)
        #f'neo/neo_shuffle.csv'
    df = df.rename(columns={
        'CDR3': 'CDR3', 'pep': 'MT_pep', 'HLA_sequence': 'Pseudo_sequence',
        'label': 'Label'
    })
    """
        #df = pd.read_csv(os.path.join(path, f'heterograph/{type}_data.csv'),header=0)  
    if type=="train" or type=="val":
        df = pd.read_csv(os.path.join(path, f'Base/reftcr_5X/PISTE_{type}_all_fold{fold_num}.csv'), header=0)
        #PISTE/shuffle_5X/PISTE_{type}_all_fold{fold_num}.csv
    elif type=="Covid19":
        df = pd.read_csv(os.path.join(path, f'Covid19/Covid19_reftcr.csv'), header=0)
        #f'Covid19/Covid19_shuffle.csv'
    elif type == "test":
        df = pd.read_csv(os.path.join(path, f'test/test_reftcr.csv'), header=0)
        #f'test/test_shuffle.csv'
    elif type == "neo":
        df = pd.read_csv(os.path.join(path, f'neo/neo_reftcr.csv'), header=0)
        #f'neo/neo_shuffle.csv'
    df = df.rename(columns={
        'CDR3': 'CDR3', 'pep': 'MT_pep', 'HLA_sequence': 'Pseudo_sequence',
        'label': 'Label'
    })
   
    hla_pseudo = pd.read_csv(os.path.join(path, 'Base/common_hla_sequence.csv'))
    # 1. 验证并过滤CDR3和肽序列
    # 检查CDR3序列有效性
    invalid_cdr3 = df['CDR3'].apply(check)
    # 检查肽序列有效性
    invalid_pep = df['MT_pep'].apply(check)
    # 过滤无效序列
    initial_count = len(df)
    df = df[~invalid_cdr3 & ~invalid_pep]
    print(f"[INFO] 过滤掉 {initial_count - len(df)} 条包含无效氨基酸的样本")

    # 2. 处理HLA伪序列
    # 创建HLA类型到伪序列的映射，提高查询效率
    if pseudo_noexist:
         hla_map = dict(zip(hla_pseudo['HLA_type'], hla_pseudo['Pseudo_sequence']))
         # 为每条记录添加伪序列
         df['Pseudo_sequence'] = df['HLA_type'].map(hla_map)
         # 过滤没有对应伪序列的记录
         hla_initial_count = len(df)
         df = df.dropna(subset=['Pseudo_sequence'])
         print(f"[INFO] 过滤掉 {hla_initial_count - len(df)} 条没有对应HLA伪序列的样本")

    # 生成样本列表
    samples = list(zip(
        df["CDR3"],
        df["MT_pep"],
        df["HLA_type"],
        df["Pseudo_sequence"],
        df["Label"]
    ))

    # 获取唯一序列列表
    unique_cdr3 = sorted(df["CDR3"].unique().tolist())
    unique_pep = sorted(df["MT_pep"].unique().tolist())
    unique_hla = sorted(df["Pseudo_sequence"].unique().tolist())


    print(f"[INFO] 有效样本总数: {len(samples)}")
    print(f"[INFO] unique_cdr3: {len(unique_cdr3)}, unique_pep: {len(unique_pep)}, unique_hla: {len(unique_hla)}")


    return samples, unique_cdr3, unique_pep, unique_hla

def check(seq):
        valid_aa = list('ACDEFGHIKLMNPQRSTVWY')
        for aa in seq:
            if aa not in valid_aa:
                return True  # 发现无效氨基酸，返回True表示需要过滤
        return False  # 所有氨基酸都有效，返回False表示保留