"""Small causal models trained on manually reviewed, group-isolated phase windows."""
from copy import deepcopy

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn

from .models import TemporalCNN, TemporalGRU
from .phases import LABELS
from .training import seed_cpu


def fit_phases(train, validation, *, seed=10, epochs=30, patience=6):
    """Select each architecture using validation F1, with training-only scaling and weighting."""
    seed_cpu(seed)
    classes=len(LABELS)
    x,y=train
    vx,vy=validation
    if any(set(labels)!=set(range(classes)) for labels in (y,vy)):
        raise ValueError("Training and validation both require reviewed support for every phase.")
    if epochs<1 or patience<1 or x.ndim!=3 or vx.shape[1:]!=x.shape[1:]:
        raise ValueError("Invalid phase tensor contract or training schedule.")
    valid=np.isfinite(x)
    count=valid.sum(axis=(0,1))
    filled=np.where(valid,x,0.)
    mean=filled.sum(axis=(0,1))/np.maximum(count,1)
    std=np.sqrt(np.sum(np.where(valid,(filled-mean)**2,0.),axis=(0,1))/np.maximum(count,1))
    std=np.where(std>1e-6,std,1.)
    x,vx=encode(x,mean,std),encode(vx,mean,std)
    target=torch.from_numpy(np.asarray(y,dtype=np.int64))
    counts=np.bincount(y,minlength=classes)
    weights=torch.tensor(len(y)/(classes*counts),dtype=torch.float32)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    models={}
    for name,cls in (("gru",TemporalGRU),("tcn",TemporalCNN)):
        seed_cpu(seed)
        model=cls(x.shape[-1],32,classes)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
        curve=[]
        best=(-1.,None)
        stale=0
        for epoch in range(epochs):
            model.train()
            losses=[]
            for indices in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                loss=loss_fn(model(x[indices]),target[indices])
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            schedule.step()
            with torch.inference_mode():
                prediction=model.eval()(vx).argmax(1).numpy()
            f1=float(f1_score(vy,prediction,labels=range(classes),average="macro",zero_division=0))
            curve.append({"epoch":epoch+1,"validation_macro_f1":f1,"train_loss":float(np.mean(losses))})
            if f1>best[0]:
                best=f1,deepcopy(model.state_dict())
                stale=0
            else:
                stale+=1
            if stale>=patience:
                break
        models[name]={"weights":best[1],"validation_macro_f1":best[0],"learning_curve":curve}
    return {"models":models,"mean":mean,"std":std,"seed":seed}


def encode(values,mean,std):
    valid=np.isfinite(values)
    normalized=np.where(valid,(values-mean)/std,0.)
    return torch.from_numpy(np.concatenate((normalized,valid),axis=-1).astype(np.float32))
