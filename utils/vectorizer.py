import numpy as np
# ========== 向量化部分 ==========
# 该函数用于获取TF-IDF加权的词向量表示
# tokens_list: 分词后的文本列表，每个元素是一个分词列表
# model: 词向量模型，如Word2Vec模型
# tfidf: TF-IDF模型
from tqdm import tqdm
# vectorizer.py
from .lexicon import LexiconAnalyzer

def get_weighted_avg_w2v(tokens, model, lex_analyzer, alpha=0.3):
    """基于现有 LexiconAnalyzer 的情感加权词向量"""
    vectors = []
    total_weight = 0
    for word in tokens:
        if word in model.wv:
            base_vec = model.wv[word]
            # 通过 LexiconAnalyzer 判断情感属性
            if word in lex_analyzer.pos_lex:
                weight = 1 + alpha
            elif word in lex_analyzer.neg_lex:
                weight = 1 - alpha
            else:
                weight = 1
            vectors.append(base_vec * weight)
            total_weight += weight
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)
def get_sequence_w2v(token_lists, model, max_len=50):
    """
    生成序列词向量矩阵
    参数：
        token_lists: 二维列表 [[word1, word2,...], ...]
        model: 预训练的词向量模型
        max_len: 最大序列长度
    返回：
        numpy数组 shape: (样本数, 序列长度, 词向量维度)
    """
    vector_size = model.vector_size
    sequences = []
    
    for tokens in tqdm(token_lists, desc="Generating sequence vectors"):
        seq = []
        for word in tokens[:max_len]:  # 截断长序列
            if word in model.wv:
                seq.append(model.wv[word])
        # 填充短序列
        if len(seq) < max_len:
            seq += [np.zeros(vector_size)] * (max_len - len(seq))
        sequences.append(np.array(seq))
    
    return np.array(sequences)

def get_avg_w2v(token_lists, model):
    """保留原有的平均词向量方法（供对照使用）"""
    vector_size = model.vector_size
    vectors = []
    
    for tokens in token_lists:
        vec = np.zeros(vector_size)
        count = 0
        for word in tokens:
            if word in model.wv:
                vec += model.wv[word]
                count += 1
        if count > 0:
            vec /= count
        vectors.append(vec)
    
    return np.array(vectors)
def get_tfidf_weighted_w2v(tokens_list, model, tfidf):
    # 将TF-IDF模型中的特征名和对应的IDF值存储在字典中
    idf_dict = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    result = []
    # 遍历每个分词列表
    for tokens in tokens_list:
        vecs, weights = [], []
        # 遍历每个分词列表中的单词
        for word in tokens:
            # 检查单词是否在词向量模型中且在IDF字典中
            if word in model.wv and word in idf_dict:
                # 将单词的词向量乘以其IDF值，并添加到vecs列表中
                vecs.append(model.wv[word] * idf_dict[word])
                # 将单词的IDF值添加到weights列表中
                weights.append(idf_dict[word])
        # 如果vecs列表不为空
        if vecs:
            # 计算加权平均词向量，并添加到结果列表中
            result.append(np.sum(vecs, axis=0) / np.sum(weights))
        else:
            # 如果vecs列表为空，添加一个全零向量
            result.append(np.zeros(model.vector_size))
    return np.array(result)

# 该函数用于获取平均词向量表示
# tokens_list: 分词后的文本列表，每个元素是一个分词列表
# model: 词向量模型，如Word2Vec模型
def get_avg_w2v(tokens_list, model):
    vecs = []
    vector_size = model.vector_size
    # 遍历每个分词列表
    for tokens in tokens_list:
        # 获取分词列表中每个单词的词向量，前提是该单词在词向量模型中
        word_vecs = [model.wv[w] for w in tokens if w in model.wv]
        # 如果word_vecs列表不为空
        if word_vecs:
            # 计算平均词向量，并添加到vecs列表中
            vecs.append(np.mean(word_vecs, axis=0))
        else:
            # 如果word_vecs列表为空，添加一个全零向量
            vecs.append(np.zeros(model.vector_size))
    return np.array(vecs)

# 该函数用于获取融合向量表示，融合了平均池化和最大池化的结果
# tokens_list: 分词后的文本列表，每个元素是一个分词列表
# model: 词向量模型，如Word2Vec模型
def get_fusion_vectors(tokens_list, model):
    vecs = []
    # 遍历每个分词列表
    for tokens in tokens_list:
        # 获取分词列表中每个单词的词向量，前提是该单词在词向量模型中
        word_vecs = [model.wv[w] for w in tokens if w in model.wv]
        # 如果word_vecs列表为空
        if not word_vecs:
            # 添加一个长度为模型向量维度两倍的全零向量
            vecs.append(np.zeros(model.vector_size * 2))
            continue
        word_vecs = np.array(word_vecs)
        # 计算平均池化向量
        avg_pool = np.mean(word_vecs, axis=0)
        # 计算最大池化向量
        max_pool = np.max(word_vecs, axis=0)
        # 将平均池化向量和最大池化向量拼接起来
        fusion = np.concatenate([avg_pool, max_pool])
        # 将融合向量添加到vecs列表中
        vecs.append(fusion)
    return np.array(vecs)


# 该函数用于根据指定方法获取评论的向量表示
# df_sent: 包含句子级信息的DataFrame，包含'review_id'和'tokens'列
# word2vec_model: 词向量模型，如Word2Vec模型
# method: 向量计算方法，可选值为'average'、'max'、'concat'
def get_review_vectors(df_sent, word2vec_model, method="average"):
    review_vectors = {}
    # 按评论ID对数据进行分组
    for rid, group in df_sent.groupby("review_id"):
        vectors = []
        # 遍历每个评论中的句子分词列表
        for tokens in group["tokens"]:
            # 获取分词列表中每个单词的词向量，前提是该单词在词向量模型中
            token_vecs = [word2vec_model[w] for w in tokens if w in word2vec_model]
            # 如果token_vecs列表不为空
            if token_vecs:
                if method == "average":
                    # 计算平均词向量
                    vec = np.mean(token_vecs, axis=0)
                elif method == "max":
                    # 计算最大词向量
                    vec = np.max(token_vecs, axis=0)
                elif method == "concat":
                    # 计算平均词向量
                    avg = np.mean(token_vecs, axis=0)
                    # 计算最大词向量
                    mx = np.max(token_vecs, axis=0)
                    # 将平均词向量和最大词向量拼接起来
                    vec = np.concatenate([avg, mx])
                else:
                    # 如果方法未知，抛出异常
                    raise ValueError("Unknown method.")
                # 将计算得到的向量添加到vectors列表中
                vectors.append(vec)
        # 如果vectors列表不为空
        if vectors:
            # 计算评论的平均向量，并存储在review_vectors字典中
            review_vectors[rid] = np.mean(vectors, axis=0)
    return review_vectors

# 该函数用于构建评论级别的数据集
# df_sent: 包含句子级信息的DataFrame，包含'review_id'和'tokens'列
# df_review: 包含评论级信息的DataFrame，包含'review_id'和'review_label'列
# word2vec_model: 词向量模型，如Word2Vec模型
# method: 向量计算方法，可选值为'average'、'max'、'concat'
def build_review_level_dataset(df_sent, df_review, word2vec_model, method="average"):
    # 调用get_review_vectors函数获取评论的向量表示
    review_vecs = get_review_vectors(df_sent, word2vec_model, method)
    X, y = [], []
    # 遍历评论级信息的DataFrame
    for _, row in df_review.iterrows():
        rid = row["review_id"]
        # 检查评论ID是否在评论向量字典中
        if rid in review_vecs:
            # 将评论向量添加到特征矩阵X中
            X.append(review_vecs[rid])
            # 将评论标签添加到标签向量y中
            y.append(row["review_label"])
    return np.array(X), np.array(y)

# 该函数用于从单个DataFrame构建评论级别的数据集
# df: 包含评论信息的DataFrame，包含'review_id'、'tokens'和'review_label'列
# word2vec_model: 词向量模型，如Word2Vec模型
# method: 向量计算方法，可选值为'average'、'max'、'concat'
def build_review_level_dataset_from_single_df(df, word2vec_model, method="average"):
    review_vectors = {}
    # 按评论ID对数据进行分组
    for rid, group in df.groupby("review_id"):
        vectors = []
        # 遍历每个评论中的句子分词列表
        for tokens in group["tokens"]:
            # 获取分词列表中每个单词的词向量，前提是该单词在词向量模型中
            token_vecs = [word2vec_model[w] for w in tokens if w in word2vec_model]
            # 如果token_vecs列表不为空
            if token_vecs:
                if method == "average":
                    # 计算平均词向量
                    vec = np.mean(token_vecs, axis=0)
                elif method == "max":
                    # 计算最大词向量
                    vec = np.max(token_vecs, axis=0)
                elif method == "concat":
                    # 计算平均词向量
                    avg = np.mean(token_vecs, axis=0)
                    # 计算最大词向量
                    mx = np.max(token_vecs, axis=0)
                    # 将平均词向量和最大词向量拼接起来
                    vec = np.concatenate([avg, mx])
                else:
                    # 如果方法未知，抛出异常
                    raise ValueError("Unknown method.")
                # 将计算得到的向量添加到vectors列表中
                vectors.append(vec)
        # 如果vectors列表不为空
        if vectors:
            # 计算评论的平均向量，并存储在review_vectors字典中
            review_vectors[rid] = np.mean(vectors, axis=0)

    X, y = [], []
    # 遍历评论向量字典
    for rid, vec in review_vectors.items():
        # 获取该评论ID对应的所有非空评论标签
        label_series = df[df["review_id"] == rid]["review_label"].dropna()
        # 如果非空评论标签列表不为空
        if not label_series.empty:
            # 取第一个非空标签
            label = label_series.iloc[0]
            # 将评论向量添加到特征矩阵X中
            X.append(vec)
            # 将评论标签添加到标签向量y中
            y.append(label)
    return np.array(X), np.array(y)