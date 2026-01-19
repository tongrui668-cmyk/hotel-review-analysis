import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def perform_lda_and_sentiment_analysis(df, num_topics=5, n_top_words=10):
    """
    执行 LDA 主题建模并进行多维情感划分，同时提取每个主题的关键词
    :param df: 包含分词后文本和情感标签的数据框
    :param num_topics: 主题数量，默认为 5
    :param n_top_words: 每个主题提取的关键词数量，默认10个
    :return: 包含主题信息的数据框
    """
    # 将分词后的文本转换为适合 LDA 输入的格式
    text_data = df['tokens'].apply(lambda x: ' '.join(x))
    count_vectorizer = CountVectorizer()
    X_count = count_vectorizer.fit_transform(text_data)

    # 训练 LDA 模型
    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
    lda.fit(X_count)

    # 获取每个文档的主题分布
    doc_topics = lda.transform(X_count)
    df['topic'] = np.argmax(doc_topics, axis=1)

    # 输出每个主题的关键词
    feature_names = count_vectorizer.get_feature_names_out()
    for topic_idx, topic in enumerate(lda.components_):
        top_words_idx = topic.argsort()[:-n_top_words - 1:-1]
        top_words = [feature_names[i] for i in top_words_idx]
        print(f"\n主题 {topic_idx} 的关键词：")
        print(" ".join(top_words))

    # 输出每个主题下的情感分布
    for topic in range(num_topics):
        topic_df = df[df['topic'] == topic]
        sentiment_distribution = topic_df['sentiment_label'].value_counts(normalize=True)
        print(f"\n主题 {topic} 的情感分布：")
        print(sentiment_distribution)

    return df
