# label_optimizer.py
import torch

def filter_low_confidence_samples(model, X, df, threshold=0.7):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        outputs = model(X_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()

    max_probs = probs.max(axis=1)
    preds = probs.argmax(axis=1)

    df_result = df.copy()
    df_result["predicted_label"] = preds
    df_result["confidence"] = max_probs

    low_conf_df = df_result[df_result["confidence"] < threshold]
    print(f"低置信度样本数: {len(low_conf_df)}")

    return low_conf_df
