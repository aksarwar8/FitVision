"""Feature and CPU classifier variants for matched recognition experiments."""

import numpy as np

from fitvision.recognition.sequence import CLASSES, FEATURE_COUNT, FeatureScale, aggregate

FEATURE_ARMS = ("v1", "angles", "angles-velocity", "coordinates", "orientation",
                "expanded", "expanded-no-mask", "expanded-no-view", "expanded-no-acceleration")


def channels(values, arm):
    if arm not in FEATURE_ARMS:
        raise ValueError("Unknown recognition ablation.")
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != FEATURE_COUNT:
        raise ValueError("Expected V1 pose feature windows.")
    if arm == "v1":
        return x
    if arm == "angles":
        return x[...,:10]
    if arm == "angles-velocity":
        return x[...,:20]
    if arm == "coordinates":
        return x[...,20:]
    xy = x[...,20:].reshape(*x.shape[:2],12,2)
    shoulders = (xy[...,0,:]+xy[...,1,:])/2
    length = np.linalg.norm(shoulders,axis=-1)
    usable = np.isfinite(length) & (length > .08)
    axis = shoulders/np.where(usable,length,np.nan)[...,None]
    normal = np.stack((-axis[...,1],axis[...,0]),axis=-1)
    aligned=np.stack((np.sum(xy*normal[...,None,:],axis=-1),np.sum(xy*axis[...,None,:],axis=-1)),axis=-1)
    aligned=aligned.reshape(*x.shape[:2],24)
    if arm == "orientation":
        return np.concatenate((x[...,:20],aligned),axis=-1)
    parts=[x[...,:20],aligned]
    if arm != "expanded-no-acceleration":
        accel=np.full_like(x[...,10:20],np.nan)
        accel[:,1:] = np.diff(x[...,10:20],axis=1)*10
        parts.append(accel)
    if arm != "expanded-no-view":
        shoulder_span=np.linalg.norm(xy[...,0,:]-xy[...,1,:],axis=-1)
        hip_span=np.linalg.norm(xy[...,6,:]-xy[...,7,:],axis=-1)
        parts.append(np.stack((shoulder_span,hip_span,axis[...,0]),axis=-1))
    return np.concatenate(parts,axis=-1).astype(np.float32)


def inputs(scale, values, arm, sequence):
    encoded=scale.encode(channels(values,arm))
    if sequence:
        return encoded[...,:encoded.shape[-1]//2] if arm=="expanded-no-mask" else encoded
    if arm=="expanded-no-mask":
        # Imputed zero contributes to moments and no observation flags are passed.
        data=encoded[...,:encoded.shape[-1]//2]
        return np.concatenate((data.mean(axis=1),data.std(axis=1),data.min(axis=1),data.max(axis=1)),axis=-1)
    return aggregate(encoded)


def fit_classifier(kind, arm, train, y, validation, target, *, seed=9):
    """Fit observations and scaling on train; select temporal weights on validation."""
    from sklearn.metrics import f1_score
    scale=FeatureScale.fit(channels(train,arm))
    sequence=kind in ("gru","tcn")
    X=inputs(scale,train,arm,sequence)
    V=inputs(scale,validation,arm,sequence)
    if not sequence:
        if kind=="logistic":
            from sklearn.linear_model import LogisticRegression
            model=LogisticRegression(C=.45,max_iter=700,class_weight="balanced",random_state=seed)
        elif kind=="forest":
            from sklearn.ensemble import RandomForestClassifier
            model=RandomForestClassifier(n_estimators=160,max_depth=8,min_samples_leaf=3,n_jobs=1,
                                         class_weight="balanced",random_state=seed)
        elif kind=="lightgbm":
            from lightgbm import LGBMClassifier
            model=LGBMClassifier(n_estimators=100,max_depth=5,num_leaves=15,learning_rate=.05,min_child_samples=8,
                                 class_weight="balanced",random_state=seed,n_jobs=1,verbosity=-1)
        else:
            raise ValueError("Unknown classifier.")
        model.fit(X,y)
        # The sklearn wrapper adds feature names internally. Use the validated native booster for arrays.
        infer=model.booster_.predict if kind=="lightgbm" else model.predict_proba
        return lambda values: infer(inputs(scale,values,arm,False)),None

    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if kind=="gru":
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru=nn.GRU(X.shape[-1],24,batch_first=True)
                self.head=nn.Linear(24,len(CLASSES))

            def forward(self,x):
                return self.head(self.gru(x)[1][-1])
    else:
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv=nn.Sequential(nn.Conv1d(X.shape[-1],24,5,padding=2),nn.ReLU(),
                                        nn.Conv1d(24,24,5,padding=4,dilation=2),nn.ReLU())
                self.head=nn.Linear(48,len(CLASSES))

            def forward(self,x):
                states=self.conv(x.transpose(1,2))
                return self.head(torch.cat((states.mean(-1),states.amax(-1)),dim=-1))
    model=Net()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    loss=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(len(CLASSES)*np.bincount(y)),dtype=torch.float32))
    Xt,Yt=torch.from_numpy(X),torch.from_numpy(y.astype(np.int64))
    best_score,best_state,best_epoch=-1.,None,None
    for epoch in range(1,31):
        model.train()
        for IDs in torch.randperm(len(X)).split(32):
            optimizer.zero_grad()
            cost=loss(model(Xt[IDs]),Yt[IDs])
            cost.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            prediction=model(torch.from_numpy(V)).argmax(-1).numpy()
        score=f1_score(target,prediction,labels=np.arange(len(CLASSES)),average="macro",zero_division=0)
        if score>best_score:
            best_score,best_epoch=score,epoch
            best_state={name:p.detach().clone() for name,p in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    def predict(values):
        with torch.inference_mode():
            matrix=torch.from_numpy(inputs(scale,values,arm,True))
            return model(matrix).softmax(-1).numpy()
    return predict,best_epoch
