import torch
from models1 import TextLSTM, run_lstm_with_test
from preprocess import load_data_with_sentences
from lexicon import LexiconAnalyzer
from vectorizer import get_avg_w2v, get_weighted_avg_w2v
import numpy as np
from label_optimizer import filter_low_confidence_samples
from label import load_and_merge_labeled_samples
from models import Word2Vec
from sentiment import generate_sentiment_labels  # 添加这行导入语句
import pkuseg

seg = pkuseg.pkuseg()

def main_annotation_pipeline(
    original_data_path,
    stopword_path,
    w2v_model_path,
    pos_lex_path,  # 新增参数
    neg_lex_path,   # 新增参数
    trained_model_path="trained_lstm_model.pth",  # 默认保存路径
    threshold=0.7,
    alpha=0.3
):
    # 初始化情感词分析器（复用现有类）
    lex_analyzer = LexiconAnalyzer(pos_lex_path, neg_lex_path)
    
    # 加载Word2Vec模型
    w2v_model = Word2Vec.load(w2v_model_path)
    
    # 1. 加载数据并预处理（包含分词、停用词过滤、情感标记）
    original_data = load_data_with_sentences(original_data_path, stopword_path)
    
    # 生成加权词向量（直接调用现有方法）
    X = np.array([
        get_weighted_avg_w2v(tokens, w2v_model, lex_analyzer, alpha)
        for tokens in original_data['tokens']
    ])
    
    # 加载原始数据
    original_data = load_data_with_sentences(original_data_path, stopword_path)
    
    # 生成情感标签
    original_data = generate_sentiment_labels(original_data, token_col="tokens")
    
    # 确保数据框中有 'sentiment_label' 列
    if 'sentiment_label' not in original_data.columns:
        raise ValueError("数据框中没有 'sentiment_label' 列。请检查情感标签生成步骤。")
    
    # 使用平均词向量对原始数据进行向量化
    X_original_avg = get_avg_w2v(original_data['tokens'], w2v_model)
    
    # 加载训练好的LSTM模型
    input_size = w2v_model.vector_size
    hidden_size = 128  # 替换为训练时的实际隐藏层大小
    num_classes = 3  # 如果模型输出层有3个神经元，则表示可以预测3个类别
    # 修改后的模型初始化（使用Optuna最优参数）
    lstm_model = TextLSTM(
        embed_dim=input_size,
        hidden_dim=256,             # 使用调优后的隐藏层维度
        num_classes=3,
        dropout=0.34                # 使用调优后的dropout
    )
   
    # 定义优化器时使用最佳学习率
    optimizer = torch.optim.Adam(
        lstm_model.parameters(),
        lr=0.002306287863104487  # 最佳 lr
    )

    # 在训练前添加验证代码
    test_tokens = original_data['tokens'].iloc[0]
    print("原始向量:", get_avg_w2v([test_tokens], w2v_model)[0][:5])
    print("加权向量:", get_weighted_avg_w2v(test_tokens, w2v_model, lex_analyzer, 0.3)[:5])

    # 预期输出示例：
    # 原始向量: [0.12 0.45 -0.23 0.67 0.08]
    # 加权向量: [0.16 0.59 -0.30 0.87 0.11] (情感词权重增强)
    # 训练模型并保存
    lstm_model = run_lstm_with_test(X_original_avg, original_data['sentiment_label'])
    torch.save(lstm_model.state_dict(), trained_model_path)
    print(f"已保存LSTM模型到 {trained_model_path}")

if __name__ == "__main__":
    main_annotation_pipeline(
        "./data/hotel_reviews.txt",
        "./data/情感分析专用停用词表.txt",
        "./models/zhwiki_2019_08.sg_200d.model",
        "./data/正面词.txt",
        "./data/负面词.txt",
        trained_model_path="./models/trained_lstm_model.pth",  # 指定保存路径
        threshold=0.7
    )