"""Transfer-learned crop classifier for car/bus/truck/motorcycle detections."""
from pathlib import Path
import argparse, json, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

def build(n,pretrained=True):
    try: m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    except Exception: m=models.mobilenet_v3_small(weights=None)
    for p in m.features.parameters(): p.requires_grad=False
    m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,n)
    return m

def trans(train=False):
    ops=[transforms.Resize((192,192))]
    if train: ops += [transforms.RandomHorizontalFlip(),transforms.ColorJitter(.1,.1,.1,.03)]
    ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(ops)

def train(root,epochs=5,out='models/vehicle_classifier.pt'):
    root=Path(root); tr=datasets.ImageFolder(root/'train',transform=trans(True)); va=datasets.ImageFolder(root/'val',transform=trans())
    expected=['bus','car','motorcycle','truck']
    if tr.classes!=expected: raise ValueError(f'Expected folders {expected}, found {tr.classes}')
    model=build(len(tr.classes)); opt=torch.optim.AdamW(model.classifier.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train(); loss_sum=correct=n=0
        for x,y in DataLoader(tr,batch_size=32,shuffle=True):
            opt.zero_grad(); z=model(x); loss=lossf(z,y); loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); n+=len(y)
        model.eval(); vc=vn=0
        with torch.no_grad():
            for x,y in DataLoader(va,batch_size=32): vc+=(model(x).argmax(1)==y).sum().item(); vn+=len(y)
        print(f'Epoch {ep+1}: loss={loss_sum/n:.4f}, train_acc={correct/n:.3f}, val_acc={vc/max(vn,1):.3f}')
    q=Path(out); q.parent.mkdir(parents=True,exist_ok=True); torch.save({'state':model.state_dict(),'classes':tr.classes},q); print('Saved',q)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/crops'); p.add_argument('--epochs',type=int,default=5); a=p.parse_args(); train(a.data,a.epochs)
if __name__=='__main__': main()
