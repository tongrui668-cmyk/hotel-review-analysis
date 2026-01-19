import os


def generate_recommendations(df, output_dir):
    # 根据 df 中的负面主题生成推荐
    #negative_topics = df['topic'].tolist()
    negative_topics = df[df['pred_label'] == 0]['main_topic'].tolist()
    recommendations = []
    if 2 in negative_topics:
        recommendations.append("加强清洁")
    if 0 in negative_topics:
        recommendations.append("改善餐饮")
    if 3 in negative_topics or 4 in negative_topics:
        recommendations.append("提升服务响应速度")
    
    # 可以在这里根据 output_dir 保存建议到文件或其他地方
    with open(os.path.join(output_dir, 'recommendations.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(recommendations))
    
    return recommendations
