"""Transfer-learning image classifier with class metrics and confusion matrix."""
from pathlib import Path
import argparse, json, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models
from sklearn.metrics import classification_report,confusion_matrix

def transforms_for(train=False):
    ops=[transforms.Resize((224,224))]
    if train: ops += [transforms.RandomRotation(8),transforms.RandomHorizontalFlip()]
    ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
    return transforms.Compose(ops)

def build_model(n,pretrained=True):
    try: m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    except Exception: m=models.resnet18(weights=None)
    for p in m.parameters(): p.requires_grad=False
    m.fc=nn.Linear(m.fc.in_features,n)
    return m

def train(data,epochs=5,batch=16,out='models/medical_resnet18.pt'):
    root=Path(data); tr=datasets.ImageFolder(root/'train',transform=transforms_for(True)); va=datasets.ImageFolder(root/'val',transform=transforms_for())
    if tr.classes!=va.classes: raise ValueError('Train and val class folder names must match')
    tl=DataLoader(tr,batch_size=batch,shuffle=True); vl=DataLoader(va,batch_size=batch)
    model=build_model(len(tr.classes)); opt=torch.optim.AdamW(model.fc.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
    for e in range(epochs):
        model.train(); loss_sum=correct=n=0
        for x,y in tl:
            opt.zero_grad(); z=model(x); loss=lossf(z,y); loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); n+=len(y)
        model.eval(); vc=vn=0
        with torch.no_grad():
            for x,y in vl: vc+=(model(x).argmax(1)==y).sum().item(); vn+=len(y)
        print(f'Epoch {e+1}: loss={loss_sum/n:.4f} train_acc={correct/n:.3f} val_acc={vc/max(vn,1):.3f}')
    p=Path(out); p.parent.mkdir(parents=True,exist_ok=True); torch.save({'state':model.state_dict(),'classes':tr.classes},p); print('Saved',p)

def evaluate(data,model_path):
    ck=torch.load(model_path,map_location='cpu',weights_only=False); ds=datasets.ImageFolder(Path(data),transform=transforms_for()); model=build_model(len(ck['classes']),False); model.load_state_dict(ck['state']); model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in DataLoader(ds,batch_size=16): ys.extend(y.numpy()); ps.extend(model(x).argmax(1).numpy())
    report=classification_report(ys,ps,target_names=ck['classes'],output_dict=True,zero_division=0)
    return {'classes':ck['classes'],'classification_report':report,'confusion_matrix':confusion_matrix(ys,ps).tolist()}

def predict(image,model_path):
    from PIL import Image
    ck=torch.load(model_path,map_location='cpu',weights_only=False); model=build_model(len(ck['classes']),False); model.load_state_dict(ck['state']); model.eval(); x=transforms_for()(Image.open(image).convert('RGB')).unsqueeze(0)
    with torch.no_grad(): prob=model(x).softmax(1)[0]; i=int(prob.argmax())
    return {'predicted_class':ck['classes'][i],'confidence':float(prob[i]),'warning':'Research demo only; not a medical diagnosis.'}

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='cmd',required=True)
    t=s.add_parser('train'); t.add_argument('--data',default='data/images'); t.add_argument('--epochs',type=int,default=5)
    e=s.add_parser('evaluate'); e.add_argument('--data',default='data/images/test'); e.add_argument('--model',default='models/medical_resnet18.pt')
    q=s.add_parser('predict'); q.add_argument('--image',required=True); q.add_argument('--model',default='models/medical_resnet18.pt')
    a=p.parse_args()
    if a.cmd=='train': train(a.data,a.epochs)
    elif a.cmd=='evaluate': print(json.dumps(evaluate(a.data,a.model),indent=2))
    else: print(json.dumps(predict(a.image,a.model),indent=2))
if __name__=='__main__': main()
