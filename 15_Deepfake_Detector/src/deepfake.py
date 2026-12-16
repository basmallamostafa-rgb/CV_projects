"""Frame-level real/fake training and video-level majority-vote inference."""
from pathlib import Path
import argparse, json, cv2, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix

CLASSES=['fake','real']
def make_model(pretrained=True):
    # Transfer learning: pretrained visual features, binary classification head.
    try: m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    except Exception: m=models.efficientnet_b0(weights=None)
    for p in m.features.parameters(): p.requires_grad=False
    m.classifier[1]=nn.Linear(m.classifier[1].in_features,2)
    return m

def tfm(train=False):
    ops=[transforms.Resize((224,224))]
    if train: ops += [transforms.RandomHorizontalFlip(),transforms.ColorJitter(.12,.12,.12,.04)]
    ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(ops)

def train(data,epochs=5,batch=16,out='models/deepfake.pt'):
    root=Path(data); tr=datasets.ImageFolder(root/'train',transform=tfm(True)); va=datasets.ImageFolder(root/'val',transform=tfm())
    if tr.classes != ['fake','real']: raise ValueError("Expected class folders named fake and real (alphabetical order).")
    tl=DataLoader(tr,batch_size=batch,shuffle=True); vl=DataLoader(va,batch_size=batch)
    model=make_model(); opt=torch.optim.AdamW(model.classifier.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
    for e in range(epochs):
        model.train(); loss_sum=correct=n=0
        for x,y in tl:
            opt.zero_grad(); z=model(x); loss=lossf(z,y); loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); n+=len(y)
        model.eval(); vc=vn=0
        with torch.no_grad():
            for x,y in vl: vc+=(model(x).argmax(1)==y).sum().item(); vn+=len(y)
        print(f'Epoch {e+1}: train_loss={loss_sum/n:.4f} train_acc={correct/n:.3f} val_acc={vc/max(vn,1):.3f}')
    p=Path(out); p.parent.mkdir(parents=True,exist_ok=True); torch.save({'state':model.state_dict(),'classes':tr.classes},p); print('Saved',p)

def extract_frames(video,every=15,max_frames=120):
    cap=cv2.VideoCapture(str(video)); frames=[]; i=0
    while len(frames)<max_frames:
        ok,bgr=cap.read()
        if not ok: break
        if i%every==0:
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            # Optional face crop improves focus; if Haar finds none, retain full frame.
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY); cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
            faces=cascade.detectMultiScale(gray,1.1,4)
            if len(faces):
                x,y,w,h=max(faces,key=lambda b:b[2]*b[3]); rgb=rgb[max(0,y):y+h,max(0,x):x+w]
            from PIL import Image
            frames.append(Image.fromarray(rgb))
        i+=1
    cap.release()
    if not frames: raise ValueError('No frames could be read from video')
    return frames

def score_video(video,model_path,every=15):
    from PIL import Image
    ck=torch.load(model_path,map_location='cpu',weights_only=False); model=make_model(False); model.load_state_dict(ck['state']); model.eval()
    x=torch.stack([tfm()(im) for im in extract_frames(video,every)])
    with torch.no_grad(): probs=model(x).softmax(1)[:,0].numpy()
    # Median complements majority vote by reducing sensitivity to isolated noisy frames.
    fake=float(np.median(probs)); return {'video_label':'fake' if fake>=.5 else 'real','fake_score':fake,'frames_sampled':len(probs),'frame_fake_scores':[round(float(v),4) for v in probs]}

def main():
    ap=argparse.ArgumentParser(); s=ap.add_subparsers(dest='cmd',required=True)
    t=s.add_parser('train'); t.add_argument('--data',default='data/faces'); t.add_argument('--epochs',type=int,default=5)
    p=s.add_parser('predict'); p.add_argument('--video',required=True); p.add_argument('--model',default='models/deepfake.pt'); p.add_argument('--every',type=int,default=15)
    a=ap.parse_args(); print(json.dumps(train(a.data,a.epochs) if a.cmd=='train' else score_video(a.video,a.model,a.every),indent=2))
if __name__=='__main__': main()
