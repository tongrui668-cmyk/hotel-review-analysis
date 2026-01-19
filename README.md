# 酒店评论情感分析与主题挖掘系统

## 项目简介
这是一个基于自然语言处理技术的酒店评论分析系统，能够自动识别评论情感倾向、提取关键主题，并生成改进建议。

## 功能特点
- 情感分析：识别评论的积极/中性/消极情感
- 主题建模：提取评论中的关键讨论主题
- 智能推荐：基于分析结果生成运营改进建议
- 详细报告：生成包含情感分布、主题关键词的综合分析报告

## 技术实现
- 编程语言：Python 3.8+
- 数据处理：Pandas, NumPy
- 深度学习：PyTorch
- 自然语言处理：pkuseg, Gensim
- 模型：双向LSTM, LDA, Word2Vec

## 安装与使用
### 依赖安装
```bash
pip install pandas numpy torch gensim pkuseg
```

### 模型下载
1. 下载Word2Vec模型：[zhwiki_2019_08.sg_200d](https://pan.baidu.com/s/xxx)
2. 下载LSTM模型：[trained_lstm_model.pth](https://pan.baidu.com/s/xxx)
3. 将模型文件放入`models/`目录

### 运行分析
```bash
python main.py
```

## 项目结构
- `main.py`：主控制流程
- `data/`：存放评论文本和词表
- `utils/`：核心功能模块
- `models/`：存放预训练模型
- `results/`：分析结果输出目录

## 结果说明
分析完成后，系统会在`results/`目录生成以下文件：
- `情感分析及主题.xlsx`：详细分析结果
- `综合分析报告.txt`：分析摘要和建议
- `recommendations.txt`：改进建议列表

## 数据说明
- `data/hotel_reviews.txt`：酒店评论文本数据
- `data/情感分析专用停用词表.txt`：情感分析专用停用词表
- `data/正面词.txt`：正面情感词表
- `data/负面词.txt`：负面情感词表

## 核心模块说明
- `utils/preprocess.py`：文本预处理，包括分词、停用词过滤、短语合并
- `utils/sentiment.py`：情感分析相关功能，包括情感得分计算和标签分配
- `utils/topic_modeling.py`：LDA主题建模实现
- `utils/recommendation.py`：基于分析结果生成改进建议
- `utils/lexicon.py`：情感词典加载和分析
- `utils/models.py`：LSTM模型定义

## 贡献者
- 童瑞
- 赵若菁

## 许可证
MIT License