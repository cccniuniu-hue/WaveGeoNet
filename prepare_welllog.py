import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SEQ_LEN = 64     
STRIDE  = 1      
VAL_WELLS = None 

feature_cols = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE"]
label_col = "Facies"
well_col  = "Well Name"
depth_col = "Depth"

def handle_outliers_and_missing(df, cols):
    for col in cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())
    
    for col in cols:
        mu = df[col].mean()
        sd = df[col].std()
        z_scores = (df[col] - mu) / (sd + 1e-6)
        outlier_mask = np.abs(z_scores) > 3
        if outlier_mask.any():
            rolling_mean = df[col].rolling(window=3, center=True, min_periods=1).mean()
            df.loc[outlier_mask, col] = rolling_mean[outlier_mask]
    return df

def make_windows(df, seq_len=64, stride=1):
    X_list, y_list = [], []
    for w, g in df.groupby(well_col):
        g = g.sort_values(depth_col)
        g = handle_outliers_and_missing(g.copy(), feature_cols)
        feats  = g[feature_cols].to_numpy(dtype=np.float32)   
        labels = g[label_col].to_numpy(dtype=np.int64)        
        n = len(g)
        if n < seq_len:
            continue
        for start in range(0, n - seq_len + 1, stride):
            end = start + seq_len
            x = feats[start:end].T          
            center = start + seq_len // 2
            y = labels[center]
            X_list.append(x)
            y_list.append(y)
    X = np.stack(X_list, axis=0).astype(np.float32)  
    y = np.array(y_list, dtype=np.int64)             
    return X, y

def main():
    train_csv = "training_data.csv"
    test_csv  = "well_data_with_facies.csv"

    train_df = pd.read_csv(train_csv)
    test_df  = pd.read_csv(test_csv)

    wells = sorted(train_df[well_col].unique())
    if VAL_WELLS is None:
        val_wells = [wells[-1]]  
    else:
        val_wells = VAL_WELLS

    train_base = train_df[~train_df[well_col].isin(val_wells)].copy()
    val_base   = train_df[ train_df[well_col].isin(val_wells)].copy()

    X_train_raw, y_train_raw = make_windows(train_base, SEQ_LEN, STRIDE)
    X_val_raw,   y_val_raw   = make_windows(val_base,   SEQ_LEN, STRIDE)
    X_test_raw,  y_test_raw  = make_windows(test_df,    SEQ_LEN, STRIDE)

    x_min = X_train_raw.min(axis=(0, 2), keepdims=True)
    x_max = X_train_raw.max(axis=(0, 2), keepdims=True)
    denom = x_max - x_min + 1e-9

    X_train = (X_train_raw - x_min) / denom
    X_val   = (X_val_raw   - x_min) / denom
    X_test  = (X_test_raw  - x_min) / denom

    y_train = y_train_raw - 1
    y_val   = y_val_raw   - 1
    y_test  = y_test_raw  - 1

    counts = np.bincount(y_train)
    weights = 1.0 / (np.sqrt(counts) + 1e-6)
    weights = weights / weights.mean() 
    
    out_dir = Path("welllog_tsla_dataset")
    out_dir.mkdir(exist_ok=True)

    torch.save({
        "samples": torch.from_numpy(X_train).float(),
        "labels":  torch.from_numpy(y_train).long(),
        "class_weights": torch.from_numpy(weights).float()
    }, out_dir / "train.pt")
    
    torch.save({"samples": torch.from_numpy(X_val).float(),
                "labels":  torch.from_numpy(y_val).long()}, out_dir / "val.pt")
    torch.save({"samples": torch.from_numpy(X_test).float(),
                "labels":  torch.from_numpy(y_test).long()}, out_dir / "test.pt")

    print("Saved to:", out_dir.resolve())

if __name__ == "__main__":
    main()