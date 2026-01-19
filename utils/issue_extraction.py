import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict

def extract_high_frequency_words(df, label_col="pred_label", token_col="tokens"):
    """
    使用TF-IDF和词频统计提取高频情感词，并结合情感标签进行问题和满意点的分类。
    
    参数：
    df (pd.DataFrame): 包含评论数据的DataFrame，需包含情感标签列和分词列。
    label_col (str): 情感标签列名。
    token_col (str): 分词列名。
    
    返回：
    dict: 高频情感词的字典，按情感标签分类。
    """
    # 定义情感标签映射
    label_map = {0: "消极", 1: "中性", 2: "积极"}
    
    # 初始化TF-IDF向量化器
    tfidf_vectorizer = TfidfVectorizer(tokenizer=lambda x: x, lowercase=False)
    
    # 提取高频词的字典
    high_freq_words = defaultdict(list)
    
    for label in df[label_col].unique():
        # 筛选特定情感标签的评论
        label_df = df[df[label_col] == label]
        
        # 合并分词列表为字符串
        texts = label_df[token_col].apply(lambda x: " ".join(x))
        
        # 计算TF-IDF值
        tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        # 提取每个词的TF-IDF值
        tfidf_scores = np.mean(tfidf_matrix, axis=0)
        tfidf_words = list(zip(feature_names, tfidf_scores))
        
        # 按TF-IDF值排序并提取高频词
        tfidf_words_sorted = sorted(tfidf_words, key=lambda x: x[1], reverse=True)
        high_freq_words[label_map[label]] = [word for word, score in tfidf_words_sorted[:10]]
    
    return high_freq_words

def classify_issues_and_satisfaction(df, high_freq_words, label_col="pred_label", token_col="tokens"):
    """
    根据高频情感词和情感标签对评论进行分类，识别具体的问题和满意点。
    
    参数：
    df (pd.DataFrame): 包含评论数据的DataFrame，需包含情感标签列和分词列。
    high_freq_words (dict): 高频情感词的字典，按情感标签分类。
    label_col (str): 情感标签列名。
    token_col (str): 分词列名。
    
    返回：
    dict: 问题和满意点的分类结果。
    """
    issues = defaultdict(list)
    satisfaction = defaultdict(list)
    
    for _, row in df.iterrows():
        tokens = row[token_col]
        label = row[label_col]
        
        # 提取当前评论的情感标签对应的高频词
        label_words = high_freq_words.get(label, [])
        
        # 找出评论中包含的高频词
        matched_words = [word for word in tokens if word in label_words]
        
        # 根据情感标签分类
        if label == 0:  # 消极
            issues["问题"].extend(matched_words)
        elif label == 2:  # 积极
            satisfaction["满意点"].extend(matched_words)
    
    return {
        "问题": issues["问题"],
        "满意点": satisfaction["满意点"]
    }

def extract_issues_and_satisfaction(df, label_col="pred_label", token_col="tokens"):
    """
    提取具体的问题和满意点。
    
    参数：
    df (pd.DataFrame): 包含评论数据的DataFrame，需包含情感标签列和分词列。
    label_col (str): 情感标签列名。
    token_col (str): 分词列名。
    
    返回：
    dict: 问题和满意点的分类结果。
    """
    # 提取高频情感词
    high_freq_words = extract_high_frequency_words(df, label_col, token_col)
    
    # 根据高频情感词分类问题和满意点
    issues_satisfaction = classify_issues_and_satisfaction(df, high_freq_words, label_col, token_col)
    
    return high_freq_words, issues_satisfaction

def save_issues_and_satisfaction(issues_satisfaction, output_dir):
    """
    保存问题和满意点的分类结果。
    
    参数：
    issues_satisfaction (dict): 问题和满意点的分类结果。
    output_dir (str): 输出目录。
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存问题和满意点
    for category, words in issues_satisfaction.items():
        file_path = os.path.join(output_dir, f"{category}.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            for word in words:
                f.write(f"{word}\n")
    
    print(f"问题和满意点已保存至：{output_dir}")