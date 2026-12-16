import cv2, numpy as np, json, joblib
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
ROOT=Path(__file__).resolve().parents[1]
def feat(path):
    im=cv2.imread(str(path),0); im=cv2.resize(im,(64,64));
    hist=cv2.calcHist([im],[0],None,[16],[0,256]).flatten(); hist/=hist.sum()+1e-8
    gx=cv2.Sobel(im,cv2.CV_32F,1,0); gy=cv2.Sobel(im,cv2.CV_32F,0,1)
    return np.r_[hist,np.mean(np.abs(gx)),np.mean(np.abs(gy)),np.std(im),np.mean(im)]
def collect(split):
    X=[]; y=[]
    for label,cls in enumerate(['normal','abnormal']):
        for f in sorted((ROOT/'data'/split/cls).glob('*.png')): X.append(feat(f)); y.append(label)
    return np.asarray(X),np.asarray(y)
def run_demo():
    out=ROOT/'output'; models=ROOT/'models'; out.mkdir(exist_ok=True); models.mkdir(exist_ok=True)
    X,y=collect('train'); Xt,yt=collect('test')
    model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=18)); model.fit(X,y)
    pred=model.predict(Xt); cm=confusion_matrix(yt,pred,labels=[0,1]); report=classification_report(yt,pred,target_names=['normal','abnormal'],output_dict=True,zero_division=0)
    joblib.dump(model,models/'medical_baseline.joblib')
    np.savetxt(out/'confusion_matrix.csv',cm,fmt='%d',delimiter=',',header='pred_normal,pred_abnormal',comments='')
    (out/'evaluation_report.json').write_text(json.dumps({'model':'HOG-like intensity/gradient feature + LogisticRegression','test_samples':int(len(yt)),'confusion_matrix':cm.tolist(),'metrics':report,'warning':'Synthetic medical-like images only; not clinical data or a diagnostic tool.'},indent=2))
    # prediction visualization
    sample=ROOT/'data/test/abnormal/abnormal_00.png'; image=cv2.imread(str(sample),0); label=int(model.predict([feat(sample)])[0]); prob=model.predict_proba([feat(sample)])[0].tolist()
    cv2.imwrite(str(out/'sample_prediction.png'),image)
    (out/'sample_prediction.json').write_text(json.dumps({'image':str(sample.relative_to(ROOT)),'prediction':['normal','abnormal'][label],'probabilities':{'normal':prob[0],'abnormal':prob[1]}},indent=2))
    print('Demo complete. Test samples:',len(yt),'| model:',models/'medical_baseline.joblib')
