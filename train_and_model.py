import pandas as pd
import argparse
import datetime
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pywt
import numpy as np
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.metrics import confusion_matrix

from timm.loss import LabelSmoothingCrossEntropy
from timm.models.layers import trunc_normal_
from torchmetrics.classification import MulticlassF1Score
from baselines import LSTM_Model, BiLSTM_Model, ResNet1D_Model
from dataloader import get_datasets
from utils import get_clf_report, save_copy_of_files, str2bool, random_masking_3D

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class GeoResBlock(nn.Module):
    def __init__(self, dim, drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=7, padding=3)
        self.conv3 = nn.Conv1d(dim, dim, kernel_size=11, padding=5)
        self.act = nn.GELU()
        self.fusion = nn.Conv1d(dim * 3, dim, kernel_size=1)
        self.se = SELayer(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(drop),
            nn.Linear(dim * 4, dim), nn.Dropout(drop)
        )
    def forward(self, x):
        shortcut = x
        x_norm = self.norm1(x).transpose(1, 2)
        x1 = self.act(self.conv1(x_norm))
        x2 = self.act(self.conv2(x_norm))
        x3 = self.act(self.conv3(x_norm))
        x_fused = self.fusion(torch.cat([x1, x2, x3], dim=1))
        x_se = self.se(x_fused)
        x = shortcut + x_se.transpose(1, 2)
        x = x + self.mlp(self.norm2(x))
        return x

class CascadeGeoStage(nn.Module):
    def __init__(self, in_chans, embed_dim, dropout=0.2):
        super().__init__()
        self.init_block = nn.Sequential(
            nn.Conv1d(in_chans * 2, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.geo_res = GeoResBlock(dim=embed_dim, drop=dropout)
    def forward(self, h_freq, l_freq):
        x = torch.cat([h_freq, l_freq], dim=1)
        x = self.init_block(x)
        x = self.geo_res(x.transpose(1, 2))
        return x.transpose(1, 2)

class WaveGeoNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.num_levels = 4
        w = pywt.Wavelet('db4')
        self.register_buffer('dec_hi', torch.tensor(w.dec_hi[::-1], dtype=torch.float32).unsqueeze(0).unsqueeze(0))
        self.register_buffer('dec_lo', torch.tensor(w.dec_lo[::-1], dtype=torch.float32).unsqueeze(0).unsqueeze(0))
        self.pad = len(w.dec_hi) - 2
        self.stages = nn.ModuleList([CascadeGeoStage(args.num_channels, args.emb_dim, args.dropout_rate) for _ in range(self.num_levels)])
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(args.emb_dim, args.num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)

    def dwt_step(self, x):
        B, C, L = x.shape
        x_reshaped = x.view(B * C, 1, L)
        x_pad = F.pad(x_reshaped, (self.pad, self.pad), mode='reflect')
        low = F.conv1d(x_pad, self.dec_lo)[:, :, ::2]
        high = F.conv1d(x_pad, self.dec_hi)[:, :, ::2]
        low = F.interpolate(low, size=L, mode='linear', align_corners=False)
        high = F.interpolate(high, size=L, mode='linear', align_corners=False)
        return low.view(B, C, -1), high.view(B, C, -1)

    def forward(self, x):
        if len(x.shape) == 2: x = x.unsqueeze(1)
        elif x.shape[1] != self.args.num_channels: x = x.transpose(1, 2)
        current_lf, level_features = x, []
        for i in range(self.num_levels):
            l_sub, h_sub = self.dwt_step(current_lf)
            out = self.stages[i](h_sub, l_sub)
            if i > 0: out = out + level_features[-1]
            level_features.append(out)
            current_lf = l_sub
        feat = self.avg_pool(level_features[-1]).flatten(1)
        return self.head(feat)

class model_training(L.LightningModule):
    def __init__(self, args, class_weights=None):
        super().__init__()
        self.save_hyperparameters()
        self.args = args
        m_type = args.model_type.lower()
        if m_type == 'wavegeonet':
            self.model = WaveGeoNet(args)
        elif m_type == 'lstm':
            self.model = LSTM_Model(args.num_channels, args.num_classes, args.emb_dim)
        elif m_type == 'bilstm':
            self.model = BiLSTM_Model(args.num_channels, args.num_classes, args.emb_dim)
        elif m_type == 'resnet':
            self.model = ResNet1D_Model(args.num_channels, args.num_classes, args.emb_dim)
            
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.f1 = MulticlassF1Score(num_classes=args.num_classes)

    def forward(self, x): return self.model(x)
    def configure_optimizers(self): return optim.AdamW(self.parameters(), lr=self.args.train_lr)
    def training_step(self, batch, batch_idx):
        logits = self.model(batch[0])
        loss = self.criterion(logits, batch[1].long())
        self.log("train_loss", loss, prog_bar=True)
        return loss
    def validation_step(self, batch, batch_idx):
        logits = self.model(batch[0])
        acc = (logits.argmax(-1) == batch[1]).float().mean()
        self.log("val_acc", acc, prog_bar=True)
    def test_step(self, batch, batch_idx):
        logits = self.model(batch[0])
        acc = (logits.argmax(-1) == batch[1]).float().mean()
        self.log("test_acc", acc)

def generate_confusion_matrix(model, dataloader, save_dir, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = batch[0].to(device), batch[1]
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())
    cm = confusion_matrix(all_targets, all_preds)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
    plt.figure(figsize=(12, 10))
    sns.set(style="white")
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 12})
    plt.title('Normalized Confusion Matrix (WaveGeoNet)', fontsize=15)
    plt.ylabel('True Lithology', fontsize=12)
    plt.xlabel('Predicted Lithology', fontsize=12)
    save_path = os.path.abspath(os.path.join(save_dir, "confusion_matrix.png"))
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def save_test_results_to_csv(model, dataloader, save_dir, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    all_true_labels, all_pred_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            inputs, labels = batch[0].to(device), batch[1]
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_true_labels.extend(labels.numpy())
            all_pred_labels.extend(preds)
    df = pd.DataFrame({
        'True_Label_Index': all_true_labels,
        'Predicted_Label_Index': all_pred_labels
    })
    if class_names:
        df['True_Lithology'] = [class_names[int(i)] for i in all_true_labels]
        df['Predicted_Lithology'] = [class_names[int(i)] for i in all_pred_labels]
    df['Is_Correct'] = df['True_Label_Index'] == df['Predicted_Label_Index']
    csv_path = os.path.join(save_dir, "test_predictions.csv")
    df.to_csv(csv_path, index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='/root/autodl-tmp/best/1')
    parser.add_argument('--model_id', type=str, default='WaveGeoNet_9Class')
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--train_lr', type=float, default=1e-3)
    parser.add_argument('--emb_dim', type=int, default=64)
    parser.add_argument('--dropout_rate', type=float, default=0.2)
    parser.add_argument('--patch_size', type=int, default=8)
    parser.add_argument('--masking_ratio', type=float, default=0.4)
    parser.add_argument('--model_type', type=str, default='wavegeonet')
    args, _ = parser.parse_known_args()

    train_loader, val_loader, test_loader = get_datasets(args.data_path, args)
    args.num_channels = train_loader.dataset.x_data.shape[1] 
    max_label = int(train_loader.dataset.y_data.max())
    args.num_classes = max_label + 1

    if args.num_classes == 9:
        args.class_names = ['SS', 'CSiS', 'FSiS', 'SiSh', 'MS', 'WS', 'D', 'PS', 'BS']
    else:
        args.class_names = [f"Litho_{i}" for i in range(args.num_classes)]

    y_train = train_loader.dataset.y_data
    if isinstance(y_train, torch.Tensor): y_train = y_train.cpu().numpy()
    counts = np.bincount(y_train.astype(int))
    weights = torch.tensor(1.0 / (np.sqrt(counts) + 1e-6), dtype=torch.float32)
    weights = weights / weights.mean()

    timestamp = datetime.datetime.now().strftime('%m%d_%H%M')
    run_desc = f"{args.model_id}_{timestamp}"
    save_path = os.path.join("lightning_logs", run_desc)
    os.makedirs(save_path, exist_ok=True)

    checkpoint_cb = ModelCheckpoint(dirpath=save_path, monitor='val_acc', mode='max', filename='best')
    trainer = L.Trainer(max_epochs=args.num_epochs, accelerator="auto", devices=1, 
                        callbacks=[checkpoint_cb, TQDMProgressBar(refresh_rate=50)],
                        logger=True)
    
    model_module = model_training(args, class_weights=weights)
    trainer.fit(model_module, train_loader, val_loader)

    if os.path.exists(checkpoint_cb.best_model_path):
        best_model = model_training.load_from_checkpoint(checkpoint_cb.best_model_path, args=args, class_weights=weights)
        trainer.test(best_model, test_loader)
        try:
            save_test_results_to_csv(best_model.model, test_loader, save_path, args.class_names)
            generate_confusion_matrix(best_model.model, test_loader, save_path, args.class_names)
        except Exception as e:
            print(f"Error during post-training analysis: {e}")