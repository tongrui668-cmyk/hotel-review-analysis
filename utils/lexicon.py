"""
情感词表处理工具
功能：加载词表、词表匹配、情感词统计
"""
from collections import defaultdict
import pandas as pd

class LexiconAnalyzer:
    def __init__(self, pos_path=None, neg_path=None):
        self.pos_lex = self._load_lexicon(pos_path) if pos_path else set()
        self.neg_lex = self._load_lexicon(neg_path) if neg_path else set()
        self.all_lex = self.pos_lex | self.neg_lex
    
    @staticmethod
    def _load_lexicon(file_path):
        """加载词表文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return {line.strip() for line in f if line.strip()}
        except Exception as e:
            print(f"[WARN] 词表加载失败: {file_path} - {str(e)}")
            return set()
    
    def analyze_text(self, tokens):
        """分析文本中的情感词"""
        return {
            'pos_count': sum(1 for w in tokens if w in self.pos_lex),
            'neg_count': sum(1 for w in tokens if w in self.neg_lex)
        }
    
    def find_unmapped_words(self, df, label_type='pos', top_n=5):
        """发现未匹配的高频词"""
        target_label = 2 if label_type == 'pos' else 0
        word_freq = defaultdict(int)
        
        for tokens in df[df['pred_label'] == target_label]['tokens']:
            for w in tokens:
                if w not in self.all_lex:
                    word_freq[w] += 1
        
        return sorted(word_freq.items(), key=lambda x: -x[1])[:top_n]