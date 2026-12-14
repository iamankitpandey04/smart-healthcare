"""
model_trainer.py  —  MediPredict AI v3
=======================================
Run ONCE to generate all .pkl files:
  py model_trainer.py

Saves:
  diabetes_model_v2.pkl   diabetes_scaler.pkl   
  diabetes_features.pkl   diabetes_metrics.pkl  diabetes_comparison.pkl
  heart_model_v2.pkl      heart_scaler.pkl    
  heart_features.pkl      heart_metrics.pkl      heart_comparison.pkl
  stroke_model_v2.pkl     stroke_scaler_v2.pkl
  stroke_features.pkl     stroke_metrics.pkl     stroke_comparison.pkl
  heart_encoders.pkl      stroke_encoders.pkl
"""

import numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, f1_score, recall_score,
                              precision_recall_curve, average_precision_score)
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
import shap
from risk import positive_class, shap_base

cv5 = StratifiedKFold(5, shuffle=True, random_state=42)

def cv_auc(model, X, y):
    pipe = make_pipeline(SMOTE(random_state=42), StandardScaler(), model)
    return cross_val_score(pipe, X, y, cv=cv5, scoring='roc_auc').mean()

def get_shap_importance(model, X_sc, feat_names):
    base = shap_base(model)
    sv = positive_class(shap.TreeExplainer(base).shap_values(X_sc[:200]))
    return {name: float(v) for name, v in zip(feat_names, np.abs(sv).mean(0))}

def build_comparison(models_dict, Xte_sc, yte, thresh):
    res = {}
    for n,m in models_dict.items():
        p    = m.predict_proba(Xte_sc)[:,1]
        pred = (p>=thresh).astype(int)
        res[n] = {'acc': accuracy_score(yte,pred)*100,
                  'auc': roc_auc_score(yte,p),
                  'f1':  f1_score(yte,pred,zero_division=0),
                  'rec': recall_score(yte,pred,zero_division=0)}
    return res

# ══════════ DIABETES ══════════
print("="*55); print("TRAINING DIABETES"); print("="*55)
df = pd.read_csv('diabetes.csv')
for c in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
    df[c] = df[c].replace(0,np.nan).fillna(df[c].median())
df['Glucose_BMI']   = df['Glucose']*df['BMI']/100
df['Age_DPF']       = df['Age']*df['DiabetesPedigreeFunction']
df['Insulin_ratio'] = df['Insulin']/(df['Glucose']+1)
df['BP_BMI']        = df['BloodPressure']*df['BMI']/100
df['Glucose_sq']    = df['Glucose']**2/10000
df['BMI_sq']        = df['BMI']**2/1000
df['Age_BMI']       = df['Age']*df['BMI']/1000
feat_d = [c for c in df.columns if c!='Outcome']
X_d,y_d = df[feat_d],df['Outcome']
Xtr,Xte,ytr,yte = train_test_split(X_d,y_d,test_size=0.2,stratify=y_d,random_state=42)
Xtr_b,ytr_b = SMOTE(random_state=42,k_neighbors=5).fit_resample(Xtr,ytr)
sc_d = StandardScaler(); Xtr_sc=sc_d.fit_transform(Xtr_b); Xte_sc=sc_d.transform(Xte)
rf_d  = RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1)
xgb_d = xgb.XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=6,eval_metric='logloss',verbosity=0,random_state=42)
gb_d  = GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=5,random_state=42)
lr_d  = LogisticRegression(C=0.5,class_weight='balanced',max_iter=2000,random_state=42)
vote_d= VotingClassifier([('rf',rf_d),('xgb',xgb_d),('gb',gb_d)],voting='soft')
for m in [rf_d,xgb_d,gb_d,lr_d]: m.fit(Xtr_sc,ytr_b)
vote_d.fit(Xtr_sc,ytr_b)
prob_d=(vote_d.predict_proba(Xte_sc)[:,1]); pred_d=(prob_d>=0.38).astype(int)
fpr_d,tpr_d,_=roc_curve(yte,prob_d); prec_d,rec_d,_=precision_recall_curve(yte,prob_d)
cv_auc_d=cv_auc(VotingClassifier([('rf',RandomForestClassifier(n_estimators=150,class_weight='balanced',random_state=42)),('xgb',xgb.XGBClassifier(n_estimators=150,learning_rate=0.05,eval_metric='logloss',verbosity=0,random_state=42)),('gb',GradientBoostingClassifier(n_estimators=100,random_state=42))],voting='soft'),Xtr,ytr)
shap_d=get_shap_importance(vote_d,Xte_sc,feat_d)
m_d={'test_acc':accuracy_score(yte,pred_d)*100,'auc':roc_auc_score(yte,prob_d),'cv_auc':cv_auc_d,'f1':f1_score(yte,pred_d,zero_division=0),'recall':recall_score(yte,pred_d,zero_division=0),'avg_prec':average_precision_score(yte,prob_d),'cm':confusion_matrix(yte,pred_d),'roc':(fpr_d,tpr_d),'prc':(prec_d,rec_d),'report':classification_report(yte,pred_d,output_dict=True,zero_division=0),'features':feat_d,'threshold':0.38,'shap_importance':shap_d}
print(f"  Acc={m_d['test_acc']:.1f}%  AUC={m_d['auc']:.4f}  Recall={m_d['recall']:.4f}  F1={m_d['f1']:.4f}")
joblib.dump(vote_d,'diabetes_model_v2.pkl'); joblib.dump(sc_d,'diabetes_scaler.pkl')
joblib.dump(feat_d,'diabetes_features.pkl')
joblib.dump(m_d,'diabetes_metrics.pkl')
joblib.dump(build_comparison({'Random Forest':rf_d,'XGBoost':xgb_d,'Gradient Boosting':gb_d,'Logistic Regression':lr_d},Xte_sc,yte,0.38),'diabetes_comparison.pkl')
print("  Diabetes PKLs saved.\n")

# ══════════ HEART ══════════
print("="*55); print("TRAINING HEART DISEASE"); print("="*55)
df = pd.read_csv('heart__1_.csv').drop_duplicates().reset_index(drop=True)
le_h={}
for c in ['sex','cp','fbs','restecg','exang','slope','thal']:
    le=LabelEncoder(); df[c]=le.fit_transform(df[c].astype(str)); le_h[c]=le
df['age_thalach']=df['age']*df['thalach']/1000; df['chol_age']=df['chol']*df['age']/1000
df['bp_chol_risk']=df['trestbps']/120+df['chol']/200; df['oldpeak_age']=df['oldpeak']*df['age']/100
df['thalach_ratio']=df['thalach']/(df['age']+1)
feat_h=[c for c in df.columns if c!='target']
X_h,y_h=df[feat_h],df['target']
Xtr,Xte,ytr,yte=train_test_split(X_h,y_h,test_size=0.2,stratify=y_h,random_state=42)
Xtr_hb,ytr_hb=SMOTE(random_state=42,k_neighbors=5).fit_resample(Xtr,ytr)
sc_h=StandardScaler(); Xtr_hsc=sc_h.fit_transform(Xtr_hb); Xte_hsc=sc_h.transform(Xte)
rf_h=RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1)
xgb_h=xgb.XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=5,eval_metric='logloss',verbosity=0,random_state=42)
gb_h=GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=4,random_state=42)
lr_h=LogisticRegression(C=1.0,class_weight='balanced',max_iter=2000,random_state=42)
for m in [rf_h,xgb_h,gb_h,lr_h]: m.fit(Xtr_hsc,ytr_hb)
prob_h=rf_h.predict_proba(Xte_hsc)[:,1]; pred_h=(prob_h>=0.38).astype(int)
fpr_h,tpr_h,_=roc_curve(yte,prob_h); prec_h,rec_h,_=precision_recall_curve(yte,prob_h)
cv_auc_h=cv_auc(RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42),Xtr,ytr)
shap_h=get_shap_importance(rf_h,Xte_hsc,feat_h)
m_h={'test_acc':accuracy_score(yte,pred_h)*100,'auc':roc_auc_score(yte,prob_h),'cv_auc':cv_auc_h,'f1':f1_score(yte,pred_h,zero_division=0),'recall':recall_score(yte,pred_h,zero_division=0),'avg_prec':average_precision_score(yte,prob_h),'cm':confusion_matrix(yte,pred_h),'roc':(fpr_h,tpr_h),'prc':(prec_h,rec_h),'report':classification_report(yte,pred_h,output_dict=True,zero_division=0),'features':feat_h,'threshold':0.38,'shap_importance':shap_h}
print(f"  Acc={m_h['test_acc']:.1f}%  AUC={m_h['auc']:.4f}  Recall={m_h['recall']:.4f}  F1={m_h['f1']:.4f}")
joblib.dump(rf_h,'heart_model_v2.pkl'); joblib.dump(sc_h,'heart_scaler.pkl')
joblib.dump(le_h,'heart_encoders.pkl')
joblib.dump(feat_h,'heart_features.pkl'); joblib.dump(m_h,'heart_metrics.pkl')
joblib.dump(build_comparison({'Random Forest':rf_h,'XGBoost':xgb_h,'Gradient Boosting':gb_h,'Logistic Regression':lr_h},Xte_hsc,yte,0.38),'heart_comparison.pkl')
print("  Heart PKLs saved.\n")

# ══════════ STROKE ══════════
print("="*55); print("TRAINING STROKE"); print("="*55)
df=pd.read_csv('healthcare-dataset-stroke-data.csv')
df['bmi']=df['bmi'].fillna(df['bmi'].median())
df=df[df['gender']!='Other'].reset_index(drop=True)
if 'id' in df.columns: df=df.drop('id',axis=1)
le_s={}
for c in ['gender','ever_married','work_type','Residence_type','smoking_status']:
    le=LabelEncoder(); df[c]=le.fit_transform(df[c].astype(str)); le_s[c]=le
df['age_glucose']=df['age']*df['avg_glucose_level']/1000; df['bmi_age']=df['bmi']*df['age']/100
df['glucose_bmi']=df['avg_glucose_level']*df['bmi']/100; df['age_hypert']=df['age']*df['hypertension']
df['age_hd']=df['age']*df['heart_disease']; df['age_sq']=df['age']**2/1000
df['hypert_hd']=df['hypertension']*df['heart_disease']
feat_s=[c for c in df.columns if c!='stroke']
X_s,y_s=df[feat_s],df['stroke']
Xtr,Xte,ytr,yte=train_test_split(X_s,y_s,test_size=0.2,stratify=y_s,random_state=42)
Xtr_sb,ytr_sb=SMOTE(random_state=42,k_neighbors=5).fit_resample(Xtr,ytr)
sc_s=StandardScaler(); Xtr_ssc=sc_s.fit_transform(Xtr_sb); Xte_ssc=sc_s.transform(Xte)
spw=len(y_s[y_s==0])/len(y_s[y_s==1])
rf_s=RandomForestClassifier(n_estimators=300,max_depth=15,class_weight='balanced',random_state=42,n_jobs=-1)
xgb_s=xgb.XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=6,scale_pos_weight=spw,eval_metric='logloss',verbosity=0,random_state=42)
gb_s=GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=5,random_state=42)
lr_s=LogisticRegression(C=1.0,class_weight='balanced',max_iter=2000,random_state=42)
for m in [rf_s,xgb_s,gb_s,lr_s]: m.fit(Xtr_ssc,ytr_sb)
prob_s=rf_s.predict_proba(Xte_ssc)[:,1]; pred_s=(prob_s>=0.30).astype(int)
fpr_s,tpr_s,_=roc_curve(yte,prob_s); prec_s,rec_s,_=precision_recall_curve(yte,prob_s)
cv_auc_s=cv_auc(RandomForestClassifier(n_estimators=200,max_depth=15,class_weight='balanced',random_state=42),Xtr,ytr)
shap_s=get_shap_importance(rf_s,Xte_ssc,feat_s)
m_s={'test_acc':accuracy_score(yte,pred_s)*100,'auc':roc_auc_score(yte,prob_s),'cv_auc':cv_auc_s,'f1':f1_score(yte,pred_s,zero_division=0),'recall':recall_score(yte,pred_s,zero_division=0),'avg_prec':average_precision_score(yte,prob_s),'cm':confusion_matrix(yte,pred_s),'roc':(fpr_s,tpr_s),'prc':(prec_s,rec_s),'report':classification_report(yte,pred_s,output_dict=True,zero_division=0),'features':feat_s,'threshold':0.30,'shap_importance':shap_s}
print(f"  Acc={m_s['test_acc']:.1f}%  AUC={m_s['auc']:.4f}  Recall={m_s['recall']:.4f}  F1={m_s['f1']:.4f}")
joblib.dump(rf_s,'stroke_model_v2.pkl'); joblib.dump(sc_s,'stroke_scaler_v2.pkl')
joblib.dump(le_s,'stroke_encoders.pkl')
joblib.dump(feat_s,'stroke_features.pkl'); joblib.dump(m_s,'stroke_metrics.pkl')
joblib.dump(build_comparison({'Random Forest':rf_s,'XGBoost':xgb_s,'Gradient Boosting':gb_s,'Logistic Regression':lr_s},Xte_ssc,yte,0.30),'stroke_comparison.pkl')
print("  Stroke PKLs saved.\n")
print("="*55); print("ALL MODELS SAVED SUCCESSFULLY"); print("="*55)
