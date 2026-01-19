import pandas as pd
import re
import pkuseg

# 初始化 pkuseg 分词器（启用词性标注）
seg = pkuseg.pkuseg(model_name="tourism", postag=True)

# ================= 核心函数 =================

def split_reviews(filepath):
    """加载原始评论文件并按行分割"""
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()
    return [r.strip() for r in raw_text.split("\n") if r.strip()]

def split_into_sentences_with_id(reviews):
    """将评论拆分为句子并添加评论ID"""
    data = []
    for i, review in enumerate(reviews):
        # 清洗文本：移除非中文字符
        clean_review = re.sub(r"[^\u4e00-\u9fa5。！？]", "", review)
        sentences = re.split(r'[。！？]', clean_review)
        for s in sentences:
            if len(s.strip()) > 5:
                data.append({"review_id": i, "sentence": s.strip()})
    return pd.DataFrame(data)

def load_stopwords(file_path):
    """加载停用词表并动态添加领域停用词"""
    with open(file_path, 'r', encoding='utf-8') as f:
        stopwords = {line.strip() for line in f}
    # 动态添加高频噪声词
    stopwords.update({"房间", "没有", "还", "就是", "这个"})
    return stopwords

def merge_phrases(tokens):
    """合并情感短语"""
    phrases = {
        ("不是", "很"): "不是很",
        ("还", "可以"): "还可以",
        ("不", "推荐"): "不推荐",
        ("非常", "满意"): "非常满意",
        ("没", "有"): "没有",
        ("毫无", "意义"): "毫无意义",
        ("比较", "差"): "比较差",
        ("挺", "不错"): "挺不错"
    }
    merged = []
    i = 0
    while i < len(tokens):
        if i < len(tokens)-1 and (tokens[i], tokens[i+1]) in phrases:
            merged.append(phrases[(tokens[i], tokens[i+1])])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged

def preprocess_text(text, stopwords):
    """单句文本预处理流水线"""
    # 分词+词性标注
    words_with_pos = seg.cut(text)
    # 词性过滤（名词/动词/形容词/副词）
    allowed_pos = {"n", "v", "a", "d"}
    filtered = [
        word for word, pos in words_with_pos
        if pos in allowed_pos and word not in stopwords
    ]
    # 短语合并
    return merge_phrases(filtered)

def load_data_with_sentences(filepath, stopword_path):
    """主入口函数：加载并预处理数据"""
    # 加载停用词
    stopwords = load_stopwords(stopword_path)
    
    # 加载原始评论
    reviews = split_reviews(filepath)
    
    # 分句处理
    df_sent = split_into_sentences_with_id(reviews)
    
    # 文本预处理
    df_sent["tokens"] = df_sent["sentence"].apply(
        lambda x: preprocess_text(x, stopwords)
    )
    
    # 过滤空token列表
    return df_sent[df_sent["tokens"].apply(len) > 0]

# ================= 辅助函数 =================

if __name__ == "__main__":
    # 示例用法
    df = load_data_with_sentences(
        "data/hotel_reviews.txt",
        "data/情感分析专用停用词表.txt"
    )
    print(df.head())

# import pandas as pd
# import re
# import pkuseg

# # 初始化 pkuseg 分词器，使用旅游领域的模型
# seg = pkuseg.pkuseg(model_name="tourism", postag=True)

# # ========== 数据预处理部分 ==========

# # 从文件中读取评论并按行分割成评论列表
# def split_reviews(filepath):
#     # 以只读模式打开文件，使用 UTF-8 编码
#     with open(filepath, "r", encoding="utf-8") as f:
#         # 读取文件中的所有内容
#         raw_text = f.read()
#     # 假设每条评论以换行分隔，去除首尾空白字符，过滤掉空行
#     reviews = [r.strip() for r in raw_text.split("\n") if r.strip()]
#     return reviews

# # 将评论列表拆分成句子，并为每个句子添加评论 ID
# def split_into_sentences_with_id(reviews):
#     data = []
#     # 遍历每条评论及其索引
#     for i, review in enumerate(reviews):
#         # 使用正则表达式按句号、感叹号、问号分割评论成句子
#         sentences = re.split(r'[。！？]', review)
#         # 遍历每个句子
#         for s in sentences:
#             # 去除句子首尾的空白字符
#             s = s.strip()
#             # 只保留长度大于 5 的句子
#             if len(s) > 5:
#                 # 将评论 ID 和句子添加到数据列表中
#                 data.append({"review_id": i, "sentence": s})
#     # 将数据列表转换为 Pandas DataFrame
#     return pd.DataFrame(data)

# # 从文件中加载数据，并进行分词和停用词过滤
# def load_data(filepath, stopword_path):
#     # 以只读模式打开文件，使用 UTF-8 编码
#     with open(filepath, "r", encoding="utf-8") as f:
#         # 读取文件中的所有内容
#         raw_text = f.read()
#     # 使用正则表达式按句号、感叹号、问号、换行符分割文本成句子
#     sentences = re.split(r'[。！？\n]', raw_text)
#     # 去除句子首尾的空白字符，过滤掉长度小于等于 5 的句子
#     sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

#     # 加载停用词
#     stopwords = load_stopwords(stopword_path)
#     # 定义预处理函数，用于对句子进行分词和停用词过滤
#     def preprocess(text):
#         # 使用 pkuseg 分词器对句子进行分词
#         words = seg.cut(text)
#         # 过滤掉停用词和非中文字符
#         filtered = [w for w in words if w not in stopwords and re.match(r"[\u4e00-\u9fa5]", w)]
#         # 合并常见情感短语
#         return merge_phrases(filtered)

#     # 将句子列表转换为 Pandas DataFrame
#     df = pd.DataFrame({"sentence": sentences})
#     # 对 DataFrame 中的每个句子应用预处理函数
#     df["tokens"] = df["sentence"].apply(preprocess)
#     return df

# # 从文件中加载评论数据，拆分成句子，并进行分词和停用词过滤
# def load_data_with_sentences(filepath, stopword_path):
#     # 从文件中读取评论并按行分割成评论列表
#     reviews = split_reviews(filepath)
#     # 将评论列表拆分成句子，并为每个句子添加评论 ID
#     df_sent = split_into_sentences_with_id(reviews)
#     # 加载停用词
#     stopwords = load_stopwords(stopword_path)

#     # 定义预处理函数，用于对句子进行分词和停用词过滤
#     def preprocess(text):
#         # 使用 pkuseg 分词器对句子进行分词
#         words = seg.cut(text)
#         # 过滤掉停用词和非中文字符
#         filtered = [w for w in words if w not in stopwords and re.match(r"[\u4e00-\u9fa5]", w)]
#         # 合并常见情感短语
#         return merge_phrases(filtered)

#     # 对 DataFrame 中的每个句子应用预处理函数
#     df_sent["tokens"] = df_sent["sentence"].apply(preprocess)
#     return df_sent

# # 从文件中加载停用词
# def load_stopwords(file_path):
#     # 以只读模式打开文件，使用 UTF-8 编码
#     with open(file_path, 'r', encoding='utf-8') as f:
#         # 读取文件中的每一行，去除首尾空白字符，存储到集合中
#         return {line.strip() for line in f}

# # 合并常见情感短语
# def merge_phrases(tokens):
#     # 定义常见情感短语字典
#     phrases = {
#         ("不是", "很"): "不是很",  # 新增
#         ("还", "可以"): "还可以",
#         ("很", "一般"): "很一般",
#         ("不", "推荐"): "不推荐",
#         ("不是", "很好"): "不是很好",
#         ("非常", "满意"): "非常满意",
#         ("不", "怎么样"): "不怎么样",
#         ("挺", "不错"): "挺不错",
#         ("比较", "差"): "比较差",
#         ("没", "有"): "没有",       # 合并否定词
#         ("毫无", "意义"): "毫无意义" # 新增复杂短语
#     }
#     merged = []
#     i = 0
#     # 遍历分词列表
#     while i < len(tokens):
#         # 如果当前词和下一个词组成的短语在短语字典中
#         if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) in phrases:
#             # 将合并后的短语添加到结果列表中
#             merged.append(phrases[(tokens[i], tokens[i + 1])])
#             # 跳过下一个词
#             i += 2
#         else:
#             # 将当前词添加到结果列表中
#             merged.append(tokens[i])
#             # 移动到下一个词
#             i += 1
#     return merged

# def preprocess(text):
#     # 分词并标注词性
#     words_with_pos = seg.cut(text)
#     # 允许保留的词性（名词、动词、形容词、副词）
#     allowed_pos = {"n", "v", "a", "d"}  
#     filtered = [
#         word for word, pos in words_with_pos 
#         if pos in allowed_pos 
#         and word not in stopwords 
#         and re.match(r"[\u4e00-\u9fa5]", word)
#     ]
#     return merge_phrases(filtered)