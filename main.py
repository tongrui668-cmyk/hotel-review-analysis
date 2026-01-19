import os
import random
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from gensim.models import Word2Vec
from utils.preprocess import load_data_with_sentences
from utils.vectorizer import get_sequence_w2v
from utils.models import EnhancedTextLSTM
from utils.lexicon import LexiconAnalyzer
from utils.topic_modeling import lda_topic_modeling  # 使用您现有的topic_modeling
from utils.recommendation import generate_recommendations 

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def main():
    set_seed(42)  
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CONFIG = {
        "data_path": os.path.join(BASE_DIR, "data", "hotel_reviews.txt"),
        "pos_lex_path": os.path.join(BASE_DIR, "data", "正面词.txt"),
        "neg_lex_path": os.path.join(BASE_DIR, "data", "负面词.txt"),
        "stopwords_path": os.path.join(BASE_DIR, "data", "情感分析专用停用词表.txt"),
        "w2v_model_path": "./models/zhwiki_2019_08.sg_200d.model",
        "lstm_model_path": "./models/trained_lstm_model.pth",
        "output_dir": os.path.join(BASE_DIR, "results"),
        "seq_length": 50,
        "num_topics": 5  # 初始主题数
    }
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    try:
        # === 1. 加载数据 ===
        print("[1/7] 加载数据...")
        df = load_data_with_sentences(CONFIG['data_path'], CONFIG['stopwords_path'])
        print("数据列名：", df.columns.tolist())

        # === 2. 情感词典分析 ===
        print("[2/7] 加载情感词表...")
        lex_analyzer = LexiconAnalyzer(CONFIG['pos_lex_path'], CONFIG['neg_lex_path'])

        # === 3. 特征提取 ===
        print("[3/7] 生成文本特征...")
        w2v_model = Word2Vec.load(CONFIG['w2v_model_path'])
        X = get_sequence_w2v(df['tokens'].tolist(), w2v_model, CONFIG['seq_length'])

        # === 4. 情感预测 ===
        print("[4/7] 运行情感模型...")
        model = EnhancedTextLSTM(embed_dim=w2v_model.vector_size, hidden_dim=256, num_classes=3, bidirectional=True)
        state_dict = torch.load(CONFIG['lstm_model_path'], weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
        dataloader = DataLoader(dataset, batch_size=64)
        probs = []
        with torch.no_grad():
            for batch in dataloader:
                outputs = model(batch[0])
                probs.append(torch.softmax(outputs, dim=1))
        probs = torch.cat(probs).numpy()
        df['pred_label'] = np.argmax(probs, axis=1)
        df['confidence'] = np.max(probs, axis=1)

        # === 5. 应用改进后的词典修正 ===
        print("[5/7] 应用改进后的词典修正...")
        df = apply_stricter_lexicon_rules(df, lex_analyzer)

        # === 6. 进行主题建模 ===
        print("[6/7] 进行主题建模...")
        texts = [" ".join(tokens) for tokens in df['tokens'].tolist()]
        topics_df = lda_topic_modeling(
            texts, 
            num_topics=10,           # 尝试增加主题数量
            passes=50,              # 增加迭代次数
            alpha='auto',           # 自动优化主题稀疏性
            minimum_probability=0.02,  # 过滤低概率词
            stopwords_path=CONFIG['stopwords_path']
        )
        df = pd.concat([df, topics_df], axis=1)

        # === 7. 生成建议 ===
        print("[7/7] 提出改进建议...")
        suggestions = generate_recommendations(df, CONFIG['output_dir'])

        # === 保存分析结果 ===
        df.to_excel(os.path.join(CONFIG['output_dir'], "情感分析及主题.xlsx"), index=False)
        print(f"分析结果已保存至 {CONFIG['output_dir']}")

        # === 保存报告 ===
        generate_report(df, CONFIG['output_dir'], lex_analyzer, suggestions)

    except Exception as e:
        print(f"运行错误：{str(e)}")
        raise

def apply_stricter_lexicon_rules(df, lex_analyzer):
    df[['pos_count', 'neg_count']] = df['tokens'].apply(lambda x: pd.Series(lex_analyzer.analyze_text(x)))
    df['rule_adj'] = False

    # 进一步调整规则，增加对负面情感的敏感性
    neg_mask = (df['neg_count'] >= 1) & (df['pred_label'] != 0)  # 进一步降低负面判定的阈值
    df.loc[neg_mask, ['pred_label', 'rule_adj']] = [0, True]
    
    pos_mask = (df['pos_count'] >= 4) & (df['pred_label'] != 2)  # 提高正面判定的阈值
    df.loc[pos_mask, ['pred_label', 'rule_adj']] = [2, True]
    
    conflict_mask = (df['pos_count'] >= 2) & (df['neg_count'] >= 2)
    df.loc[conflict_mask, ['pred_label', 'rule_adj']] = [1, True]
    
    return df

def generate_report(df, output_dir, lex_analyzer, suggestions):
    label_map = {0: '消极', 1: '中性', 2: '积极'}
    sentiment_dist = df['pred_label'].map(label_map).value_counts()
    unmapped_pos = lex_analyzer.find_unmapped_words(df, 'pos', 5)
    unmapped_neg = lex_analyzer.find_unmapped_words(df, 'neg', 5)

    report = f"""
    === 情感分析报告 ===
    总样本数：{len(df):,}
    积极: {sentiment_dist.get('积极',0):,}
    中性: {sentiment_dist.get('中性',0):,}
    消极: {sentiment_dist.get('消极',0):,}

    === 主要建议 ===
    {suggestions}

    === 词表扩展建议 ===
    新增正面词：{', '.join([w[0] for w in unmapped_pos])}
    新增负面词：{', '.join([w[0] for w in unmapped_neg])}
    """
    with open(os.path.join(output_dir, "综合分析报告.txt"), 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"报告已生成：{os.path.join(output_dir, '综合分析报告.txt')}")

if __name__ == '__main__':
    main()