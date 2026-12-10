"""Process one uploaded signal in the numerical Python environment."""
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.io as sio
import torch

import common as C
import q3_transfer_diagnosis as q3
from models import DANN1DCNN


def run(folder, train):
    torch.set_num_threads(2)
    path = folder / 'signal.mat'
    arrays = [(key,shape) for key,shape,kind in sio.whosmat(path)
              if kind in {'double','single','int16','int32','int64','uint16','uint8','int8','uint32'}
              and len(shape)==2 and min(shape)==1 and C.CFG['WIN_LENGTH']<=math.prod(shape)<=512000]
    if len(arrays)!=1:
        raise ValueError('请选择包含一个单通道实数向量的 MAT 文件，长度为 4096 至 512000 个采样点。')
    key = arrays[0][0]
    signal = sio.loadmat(path,variable_names=[key])[key].ravel()
    if not np.isrealobj(signal) or not np.isfinite(signal).all() or not np.ptp(signal.astype(float)):
        raise ValueError('信号必须为有限、非常量的实数数据。')
    segments = C.zscore_segments(C.preprocess_signal(signal,C.CFG['TARGET_SR']))
    features = pd.DataFrame([C.extract_features_legacy(s,C.CFG['TARGET_RPM'],C.TARGET_BEARING) for s in segments])[C.FEATURE_NAMES_LEGACY]
    X = features.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all(): raise ValueError('信号处理产生了无效特征。')
    out = Path(C.OUTPUT_DIR)
    if train:
        source = pd.read_csv(out/'source_features_legacy.csv'); xs = source[C.FEATURE_NAMES_LEGACY].to_numpy(dtype=np.float32)
        ys = source.label.map(C.LABEL_ENCODE).to_numpy(); idx = q3.select_by_percentile(q3.compute_mmd_scores(xs,ys,X),50)
        model, _, scaler, _ = q3.train_dann(xs[idx],ys[idx],X,pretrain_epochs=3,epochs=20,target_norm=False)
        torch.save(model.state_dict(),folder/'adapted.pt'); joblib.dump(scaler,folder/'adapted_scaler.joblib')
    else:
        state = torch.load(out/'q3_dann_best.pt',map_location=q3.DEVICE,weights_only=True)
        model = DANN1DCNN(input_length=state['input_length']).to(q3.DEVICE); model.load_state_dict(state['state_dict'])
        scaler = joblib.load(out/'q3_target_scaler.joblib')
    votes = np.bincount(q3.predict_proba(model,scaler,X).argmax(1),minlength=4)
    # Permutation SHAP for the predicted class relative to the training mean.
    sample = scaler.transform(X[np.linspace(0,len(X)-1,min(len(X),16),dtype=int)])
    d = X.shape[1]; attribution = np.zeros_like(sample); rng = np.random.default_rng(42)
    for _ in range(8):
        order = rng.permutation(d); path_x = np.zeros((d+1,*sample.shape),dtype=np.float32)
        for k,j in enumerate(order):
            path_x[k+1] = path_x[k]; path_x[k+1,:,j] = sample[:,j]
        with torch.no_grad():
            prob = model(torch.from_numpy(path_x.reshape(-1,d)).to(q3.DEVICE))[0].softmax(1)[:,int(votes.argmax())].cpu().numpy().reshape(d+1,-1)
        attribution[:,order] += np.diff(prob,axis=0).T / 8
    scores = np.abs(attribution).mean(axis=0)
    result = dict(counts=dict(zip(C.CLASS_NAMES,map(int,votes))),median=features.median().to_dict(),
                  shap=[dict(name=C.FEATURE_NAMES_LEGACY[j],mean_abs_shap=float(scores[j])) for j in np.argsort(-scores)[:5]])
    (folder/'latest.json').write_text(json.dumps(result,allow_nan=False),'utf8')

if __name__=='__main__':
    folder = Path(sys.argv[1]); run(folder,sys.argv[2]=='train')
