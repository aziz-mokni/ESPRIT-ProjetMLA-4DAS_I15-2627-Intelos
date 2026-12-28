import sys, warnings, json; warnings.filterwarnings("ignore"); sys.path.insert(0,"src")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from ensemble_disease.data import load_dataset, zero_missing_cols
from ensemble_disease.models import get_models
from ensemble_disease.improved import (soft_vote, evaluate_improved, make_pipeline_improved, learn_threshold)
ds="D9_diabetes_pima"; X,y=load_dataset(ds); zc=zero_missing_cols(ds)
d9=pd.read_csv("results/improved_d9.csv"); d9=d9[d9.thr_kind.astype(str)=="0.5"]
order=["Classical_Bagging","Decision_Tree","Dagging","Random_Forest","Extra_Trees","Random_Subspace","Classical_Boosting","AdaBoost","CatBoost","XGBoost","LightGBM","LogitBoost","Classical_Stacking","Two_Level_Stacking","Multi_Level_Stacking"]
art=dict(acc=[73,73,76,76,76,73,74,77,75,72,72,78,71,80,72],
 auc=[72,72,74,74,74,69,72,74,73,71,80,73,74,81,75],
 auprc=[55,53,56,56,56,51,54,57,54,52,53,58,65,59,62],
 rec=[67,67,69,69,69,56,79,77,75,72,72,78,71,80,72],
 f1=[64,64,67,67,67,60,65,77,75,72,72,77,72,80,72])
# NB: article Table 3/5/7/9/11/13 colonnes: ClassBag, DT, Dagging, RF, ET, RSub, ClassBoost, Ada, Cat, XGB, LGBM, Logit, ClassStack, 2L, ML
# (Table 3 D9 : 73 73 76 76 76 73 74 77 75 72 72 78 71 80 72 -> RF=76, ET=76 : ordre de l'article = Bagging, DT, Dagging, RF, ET, RSub)
d=d9.set_index("model").loc[order]
res={}
for k,col in [("auc","roc_auc"),("auprc","auprc"),("acc","accuracy"),("rec","recall"),("f1","f1")]:
    diff=(d[col].values-np.array(art[k])/100)*100
    res[k]=dict(mean=round(diff.mean(),1), better=int((diff>0).sum()))
print(json.dumps(res))
# ours aligned to article order: article columns are [ClassBag,DT,Dagging,RF,ET,RSub,...] same as `order` except RF/ET/Dagging positions; our order uses same names so OK.
# t-tests sur les folds du Soft_Vote
r=evaluate_improved(soft_vote(),X,y,zc,n_repeats=2,learn_thr=False)
for k,col,ref in [("acc","accuracy",0.80),("auc","roc_auc",0.81),("auprc","auprc",0.65)]:
    t,p=stats.ttest_1samp(r[col],ref); print(k,"SoftVote mean",round(r[col].mean(),3),"t",round(t,2),"p",round(p,4))
# held-out 80/20
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
rows=[]
allm=get_models(); allm["Soft_Vote"]=soft_vote()
for n in ["Random_Forest","AdaBoost","Extra_Trees","Soft_Vote"]:
    pipe=make_pipeline_improved(Xtr,allm[n],zc)
    cvf=np.mean([cross_val_score(make_pipeline_improved(Xtr,allm[n],zc),Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=1),scoring="f1")][0])
    pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]
    thr=learn_threshold(pipe,Xtr,ytr) if n=="Soft_Vote" else 0.5
    rows.append(dict(model=n,f1_val=cvf,f1_test=f1_score(yte,p>=thr),f1_test05=f1_score(yte,p>=0.5),auc=roc_auc_score(yte,p),thr=thr))
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv("results/improved_d9_heldout.csv",index=False)
