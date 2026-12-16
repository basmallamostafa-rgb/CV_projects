"""Arabic character OCR: preprocessing, CNN training, evaluation and prediction."""
from pathlib import Path
import argparse, json
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix

class ArabicCharDataset(Dataset):
    def __init__(self, root, size=64):
        self.root=Path(root); self.size=size
        self.classes=sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.items=[(f,i) for i,c in enumerate(self.classes) for f in (self.root/c).rglob('*') if f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}]
        if not self.items: raise ValueError(f'No images found in class folders under {root}')
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        path,label=self.items[i]
        im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        im=preprocess(im,self.size)
        return torch.from_numpy(im[None].astype('float32')/255),label

def preprocess(gray,size=64):
    if gray is None: raise ValueError('Could not read input image')
    # Adaptive threshold helps separate ink from uneven paper illumination.
    gray=cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21,8)

class SmallCNN(nn.Module):
    def __init__(self,n):
        super().__init__(); self.features=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(128,n))
    def forward(self,x): return self.head(self.features(x))

def train(data,epochs=12,batch=64,out='models/arabic_cnn.pt'):
    ds=ArabicCharDataset(data); loader=DataLoader(ds,batch_size=batch,shuffle=True,num_workers=0)
    model=SmallCNN(len(ds.classes)); opt=torch.optim.AdamW(model.parameters(),lr=1e-3); loss_fn=nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train(); total=correct=seen=0
        for x,y in loader:
            opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            total+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); seen+=len(y)
        print(f'Epoch {ep+1}/{epochs} loss={total/seen:.4f} train_acc={correct/seen:.3f}')
    p=Path(out); p.parent.mkdir(parents=True,exist_ok=True); torch.save({'state':model.state_dict(),'classes':ds.classes},p)
    print('Saved',p,'classes:',len(ds.classes))

def predict(image,model_path):
    ck=torch.load(model_path,map_location='cpu',weights_only=False); model=SmallCNN(len(ck['classes'])); model.load_state_dict(ck['state']); model.eval()
    gray=cv2.imread(str(image),0); x=torch.from_numpy(preprocess(gray)[None,None].astype('float32')/255)
    with torch.no_grad(): prob=model(x).softmax(1)[0]; idx=int(prob.argmax())
    return {'character_label':ck['classes'][idx],'confidence':float(prob[idx])}

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',default='data/characters'); t.add_argument('--epochs',type=int,default=12)
    p=sub.add_parser('predict'); p.add_argument('--image',required=True); p.add_argument('--model',default='models/arabic_cnn.pt')
    a=ap.parse_args()
    if a.cmd=='train': train(a.data,a.epochs)
    else: print(json.dumps(predict(a.image,a.model),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
