# 模型文件说明

本目录存放项目所需的预训练模型文件。由于模型文件较大，未包含在版本控制中，请按照以下说明下载并放置相应的模型文件。

## 所需模型

1. **Word2Vec模型**：
   - 文件名：`zhwiki_2019_08.sg_200d.model`
   - 下载链接：[zhwiki_2019_08.sg_200d](https://pan.baidu.com/s/xxx)
   - 说明：基于中文维基百科训练的词向量模型，用于文本特征提取

2. **LSTM情感分析模型**：
   - 文件名：`trained_lstm_model.pth`
   - 下载链接：[trained_lstm_model.pth](https://pan.baidu.com/s/xxx)
   - 说明：预训练的双向LSTM模型，用于情感分类

3. **BERT模型（可选）**：
   - 文件名：`bert-base-chinese.zip`
   - 下载链接：[bert-base-chinese](https://huggingface.co/bert-base-chinese)
   - 说明：中文BERT基础模型，可用于更复杂的文本分析任务

## 模型文件结构

下载完成后，models目录应包含以下文件：

```
models/
├── zhwiki_2019_08.sg_200d.model
├── zhwiki_2019_08.sg_200d.model.syn1neg.npy
├── zhwiki_2019_08.sg_200d.model.wv.syn0.npy
├── zhwiki_2019_08.sg_200d.word2vec
├── trained_lstm_model.pth
└── README.md
```

## 注意事项

- 模型文件较大，请确保有足够的存储空间
- 下载完成后，请验证文件完整性
- 如果模型文件路径有变更，请修改`main.py`中的配置参数