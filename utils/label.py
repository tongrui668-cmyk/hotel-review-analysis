# label.py
import pandas as pd

def load_and_merge_labeled_samples(df_train, labeled_file="低置信度样本.xlsx"):
    # 读取人工标注文件
    df_low = pd.read_excel(labeled_file)
    df_low = df_low[df_low["人工标签"].notna()]  # 只保留有人工标签的样本
    df_low["label"] = df_low["人工标签"]
    
    # 合并到原训练集
    df_train = pd.concat([df_train, df_low], ignore_index=True)
    return df_train
