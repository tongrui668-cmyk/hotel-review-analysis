# topic_modeling.py
import pandas as pd
from gensim import corpora, models

def lda_topic_modeling(texts, num_topics=5, stopwords_path=None, passes=10, alpha="symmetric", minimum_probability=0.01):
    # 加载停用词表
    stopwords = set()
    if stopwords_path:
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            stopwords = set(line.strip() for line in f if line.strip())

    # 分词并去停用词
    processed_texts = [[word for word in text.split() if word not in stopwords] for text in texts]

    # 创建字典和语料库
    dictionary = corpora.Dictionary(processed_texts)
    dictionary.filter_extremes(no_below=5, no_above=0.6)
    corpus = [dictionary.doc2bow(text) for text in processed_texts]

    # 训练 LDA 模型
    lda_model = models.LdaModel(
        corpus,
        num_topics=num_topics,
        id2word=dictionary,
        random_state=42,
        passes=passes,
        iterations=400,
        alpha=alpha,  # 自动调整文档-主题分布的参数
        eta='auto' ,    # 自动调整主题-词汇分布的参数
        minimum_probability=minimum_probability
    )

    # 获取每个文档的主话题
    main_topics = []
    for doc_bow in corpus:
        topic_probs = lda_model.get_document_topics(doc_bow)
        main_topic = max(topic_probs, key=lambda x: x[1])[0]
        main_topics.append(main_topic)

    # 生成每个主题的关键词
    topic_keywords = {}
    for idx, topic in lda_model.show_topics(num_topics=num_topics, num_words=10, formatted=False):
        keywords = [word for word, prob in topic if len(word) > 1 and word not in stopwords]
        topic_keywords[idx] = ', '.join(keywords[:5])  # 每个主题保留前5个关键词

    # 输出主题关键词
    print("======== 所有主题关键词 ========")
    for idx in range(num_topics):
        print(f"主题 {idx}: {topic_keywords[idx]}")
    print("================================")

    # 构造 DataFrame
    topics_df = pd.DataFrame({'main_topic': main_topics})
    topics_df['topic_keywords'] = topics_df['main_topic'].map(topic_keywords)
    
    return topics_df