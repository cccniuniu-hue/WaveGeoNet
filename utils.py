from sklearn.metrics import classification_report, accuracy_score
import pandas as pd
import datetime
import torch
import os
import shutil
import inspect
from einops import rearrange
import numpy as np

def get_clf_report(model, dataloader, save_dir, class_names):
    model.eval()
    model = model.cuda()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch in dataloader:
            try:
                data = batch['samples'].type(torch.float).cuda()
                labels = batch['labels'].to(torch.int64).cuda()
            except:
                data, labels = batch
                data = data.type(torch.float).cuda() 
                labels = labels.squeeze().to(torch.int64).cuda()

            # to the model ...
            logits = model(data)

            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            targets.extend(labels.cpu().numpy())

    all_labels_indices = list(range(len(class_names)))

    clf_report = classification_report(
        targets, 
        predictions, 
        labels=all_labels_indices,   
        target_names=class_names,
        digits=4, 
        output_dict=True,
        zero_division=0             
    )
    
    df = pd.DataFrame(clf_report).transpose() 
    
    accuracy = accuracy_score(targets, predictions)
    print(f"\n[Result] Test Accuracy: {accuracy:.4f}")
    
    timestamp = datetime.datetime.now().strftime('%m%d_%H%M')
    file_name = f"Classification_Report_{timestamp}.xlsx"
    report_save_path = os.path.join(save_dir, file_name)
    
    try:
        df.to_excel(report_save_path)
        print(f"[Result] Report saved to: {report_save_path}")
    except Exception as e:
        print(f"[Warning] Failed to save Excel: {e}")
        print(df) 

def save_copy_of_files(checkpoint_callback):
    caller_frame = inspect.currentframe().f_back
    caller_filename = caller_frame.f_globals["__file__"]
    caller_script_path = os.path.abspath(caller_filename)
    destination_directory = checkpoint_callback.dirpath
    os.makedirs(destination_directory, exist_ok=True)
    shutil.copy(caller_script_path, destination_directory)

import argparse
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def random_masking_3D(xb, mask_ratio):
    bs, L, D = xb.shape
    x = xb.clone()
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(bs, L, device=xb.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
    x_removed = torch.zeros(bs, L - len_keep, D, device=xb.device)
    x_ = torch.cat([x_kept, x_removed], dim=1)
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D))
    mask = torch.ones([bs, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_masked, x_kept, mask, ids_restore