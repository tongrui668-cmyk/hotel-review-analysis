# sentiment.py

# ========== 情感词典部分 ==========
positive_words = set(["好", "满意", "干净", "方便", "舒适", "喜欢", "推荐", "热情", "漂亮", "赞", "还可以", "挺不错", "非常满意"])
negative_words = set(["差", "失望", "脏", "吵", "不推荐", "小", "贵", "冷漠", "难吃", "糟糕", "很一般", "比较差", "不怎么样"])

def compute_sentiment_score(tokens):
     # 初始化积极情感得分和消极情感得分
    pos, neg = 0, 0
    # 遍历分词列表中的每个词
    for word in tokens:
        if word in positive_words:
             # 如果词在积极情感词集合中，积极情感得分加 1
            pos += 1
        elif word in negative_words:
            # 如果词在消极情感词集合中，消极情感得分加 1
            neg += 1
    # 最终情感得分是积极情感得分减去消极情感得分
    return pos - neg

# def assign_sentiment_label(score, threshold=1):
#     if score > threshold:
#         return 1
#     elif score < -threshold:
#         return -1
#     else:
#         return 0
# 修改 generate_sentiment_labels 函数，将标签转换为 [0, 1, 2] 范围
# 根据情感得分分配情感标签
def assign_sentiment_label(score, threshold=1):
    if score > threshold:
        return 2  # 情感分数高 => 积极
    elif score < -threshold:
        return 0  # 情感分数低 => 消极
    else:
        return 1  # 分数中间 => 中性

def generate_sentiment_labels(df, token_col="tokens"):
    scores = df[token_col].apply(compute_sentiment_score)
    labels = scores.apply(assign_sentiment_label)
    df["sentiment_label"] = labels
    return df

# 聚合评论下所有句子的情感标签
def aggregate_sentiment_by_review(df, review_id_col="review_id", label_col="sentiment_label"):
     # 定义多数投票函数，用于确定一个评论中所有句子情感标签的多数结果
    def majority_vote(labels):
        counts = labels.value_counts()
        if counts.empty:
            return 1  # 默认中性
          # 返回出现次数最多的情感标签
        return counts.idxmax()
    # 按评论 ID 分组，对每个组内的情感标签应用多数投票函数
    review_df = df.groupby(review_id_col)[label_col].apply(majority_vote).reset_index()
     # 设置新的列名
    review_df.columns = [review_id_col, "review_label"]
    return review_df

# 为 DataFrame 中的每个句子生成情感得分和情感标签
def generate_sentiment_labels(df, token_col="tokens"):
    scores = df[token_col].apply(compute_sentiment_score)
    labels = scores.apply(assign_sentiment_label)
    df["sentiment_score"] = scores
    df["sentiment_label"] = labels
    return df
