"""Compare compact CNNs and frozen pretrained encoders on steel defect images."""
import argparse, csv, hashlib, json, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from PIL import Image, ImageFilter, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES=['crazing','inclusion','patches','pitted_surface','rolled_in_scale','scratches']
ALIASES=dict(zip(['cr','in','pa','ps','rs','sc'],CLASSES))

def category(p):
    for name in [p.parent.name,p.stem]:
        s=name.lower().replace('-','_').replace(' ','_')
        for c in CLASSES:
            if s==c or s.startswith(c+'_') or s.startswith(c+'('): return c
        for a,c in ALIASES.items():
            if s==a or s.startswith(a+'_') or (s.startswith(a) and s[len(a):].isdigit()): return c
    return None

def load(root):
    rows=[]; seen={}; conflicts=set(); bad=[]
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower() not in {'.png','.jpg','.jpeg','.bmp'} or p.name.startswith('.') or any(x.lower() in {'annotations','masks','labels'} for x in p.parts): continue
        c=category(p)
        if c is None: continue
        try:
            with Image.open(p) as im: a=np.array(im.convert('L'))
            if min(a.shape)<8: raise ValueError('tiny image')
        except (OSError,ValueError) as e: bad.append([str(p),str(e)]); continue
        h=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
        if h in seen:
            if seen[h][1]!=CLASSES.index(c): conflicts.add(h)
            bad.append([str(p),'exact duplicate']); continue
        seen[h]=(str(p),CLASSES.index(c),a)
    for h in conflicts: bad.append([seen[h][0],'conflicting label']); del seen[h]
    rows=list(seen.values())
    if set(r[1] for r in rows)!=set(range(6)): raise ValueError('Expected six NEU classes; check --data and filenames.')
    return rows,bad

def synthetic(n=30):
    rng=np.random.default_rng(42); rows=[]; yy,xx=np.mgrid[:96,:96]
    for c in range(6):
        for i in range(n):
            a=rng.normal(125,12,(96,96)); phase=rng.uniform(0,6); x,y=rng.integers(25,70,2)
            if c==0: a-=45*(np.abs(np.sin(xx/5+yy/7+phase))<.15)
            if c==1: a-=65*((xx-x)**2+(yy-y)**2<80)
            if c==2: a+=40*((abs(xx-x)<16)&(abs(yy-y)<12))
            if c==3: a-=50*((xx%13<3)&(yy%13<3))
            if c==4: a+=30*np.sin(yy/3+phase)
            if c==5: a-=65*(abs(xx-x-(yy-y)*.4)<2)
            rows.append((f'generated_{c}_{i}',c,np.clip(a,0,255).astype('uint8')))
    return rows,[]

def perturb(im, mode, seed):
    if mode=='noise': return Image.fromarray(np.clip(np.asarray(im,dtype=float)+np.random.default_rng(seed).normal(0,20,(im.height,im.width)),0,255).astype('uint8'))
    if mode=='blur': return im.filter(ImageFilter.GaussianBlur(2))
    if mode=='dark': return ImageEnhance.Brightness(im).enhance(.55)
    return im

class Images(Dataset):
    def __init__(self,rows,ids,size,augment=False,mode='clean'):
        self.rows=rows; self.ids=list(ids); self.mode=mode
        aug=[T.RandomHorizontalFlip(),T.RandomVerticalFlip(),T.RandomRotation(12),T.ColorJitter(brightness=.2,contrast=.2)] if augment else []
        self.transform=T.Compose([T.Resize((size,size)),*aug,T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i]; _,y,a=self.rows[j]; im=perturb(Image.fromarray(a),self.mode,j).convert('RGB')
        return self.transform(im),y

def build(name,pretrained=True):
    if name=='cnn': return nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(576,6))
    if name=='resnet18':
        m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        for p in m.parameters(): p.requires_grad=False
        m.fc=nn.Linear(m.fc.in_features,6); return m
    m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    for p in m.parameters(): p.requires_grad=False
    m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,6); return m

def predict(model,loader):
    model.eval(); ys=[]; ps=[]
    with torch.inference_mode():
        for x,y in loader: ys.extend(y.tolist()); ps.extend(model(x).argmax(1).tolist())
    return np.array(ys),np.array(ps)

def fit(name,rows,tr,va,args,aug,lr,weighted):
    torch.manual_seed(args.seed); model=build(name,not args.demo)
    count=np.bincount([rows[i][1] for i in tr],minlength=6); weights=torch.tensor(len(tr)/(6*count),dtype=torch.float32) if weighted else None
    loss=nn.CrossEntropyLoss(weight=weights); opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=lr)
    dl=DataLoader(Images(rows,tr,args.size,aug),batch_size=args.batch,shuffle=True,generator=torch.Generator().manual_seed(args.seed)); vl=DataLoader(Images(rows,va,args.size),batch_size=args.batch)
    best=-1; state=None; history=[]
    for epoch in range(args.epochs):
        model.train() if name=='cnn' else model.eval() # frozen encoders keep BN statistics fixed
        total=0
        for x,y in dl:
            opt.zero_grad(); l=loss(model(x),y); l.backward(); opt.step(); total+=l.item()*len(y)
        y,p=predict(model,vl); score=f1_score(y,p,average='macro',zero_division=0); history.append({'epoch':epoch+1,'loss':total/len(tr),'val_macro_f1':score})
        if score>best: best=score; state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); return model,best,history

def metrics(y,p):
    return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'classification_report':classification_report(y,p,labels=list(range(6)),target_names=CLASSES,zero_division=0,output_dict=True),'confusion_matrix':confusion_matrix(y,p,labels=list(range(6))).tolist()}

def run(args):
    torch.set_num_threads(min(4,torch.get_num_threads())); np.random.seed(args.seed)
    rows,bad=synthetic() if args.demo else load(args.data); y=np.array([r[1] for r in rows]); ids=np.arange(len(y))
    tr,te=train_test_split(ids,test_size=.2,stratify=y,random_state=args.seed); tr,va=train_test_split(tr,test_size=.25,stratify=y[tr],random_state=args.seed)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    def write_csv(name,header,rows):
        with (out/name).open('w',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
    write_csv('splits.csv',['image','class','split'],[(rows[i][0],CLASSES[y[i]],s) for s,ix in [('train',tr),('validation',va),('test',te)] for i in ix]); write_csv('excluded.csv',['image','reason'],bad)
    configs=[('cnn_baseline','cnn',False,.001,False),('cnn_augmented','cnn',True,.001,True)]
    if not args.demo or args.all_models: configs += [('resnet18','resnet18',True,.001,True),('mobilenet','mobilenet',True,.001,True)]
    if args.tune: configs += [('cnn_augmented_low_lr','cnn',True,.0003,True)]
    records={}; fitted={}
    for tag,name,aug,lr,weighted in configs:
        print('Training',tag,flush=True); m,v,h=fit(name,rows,tr,va,args,aug,lr,weighted); fitted[tag]=m; records[tag]={'validation_macro_f1':v,'history':h,'augmentation':aug,'learning_rate':lr,'weighted_loss':weighted}
    winner=max(records,key=lambda k:records[k]['validation_macro_f1']); errors=[]
    for tag,m in fitted.items():
        r=records[tag]; r['test']={}
        for mode in ['clean','noise','blur','dark']:
            yy,pp=predict(m,DataLoader(Images(rows,te,args.size,mode=mode),batch_size=args.batch)); r['test'][mode]=metrics(yy,pp)
            if mode=='clean': errors.extend((tag,rows[i][0],CLASSES[a],CLASSES[b]) for i,a,b in zip(te,yy,pp) if a!=b)
        m.eval(); x=torch.zeros(1,3,args.size,args.size)
        with torch.inference_mode():
            for _ in range(5): m(x)
            t=time.perf_counter()
            for _ in range(30): m(x)
        r['cpu_ms_per_image']=(time.perf_counter()-t)*1000/30; r['parameters']=sum(p.numel() for p in m.parameters()); r['parameter_bytes']=sum(p.numel()*p.element_size() for p in m.parameters())
    write_csv('errors.csv',['model','image','true','predicted'],errors)
    result={'dataset':'synthetic smoke test' if args.demo else 'NEU surface defects','pretrained':not args.demo,'seed':args.seed,'image_size':args.size,'epochs':args.epochs,'counts':dict(Counter(CLASSES[i] for i in y)),'split_sizes':{'train':len(tr),'validation':len(va),'test':len(te)},'excluded':len(bad),'selected_by_validation':winner,'models':records}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:{'accuracy':v['test']['clean']['accuracy'],'macro_f1':v['test']['clean']['macro_f1'],'cpu_ms':v['cpu_ms_per_image']} for k,v in records.items()},indent=2))
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(records));
    for j,mode in enumerate(['clean','noise','blur','dark']): ax.bar(x+(j-1.5)*.19,[r['test'][mode]['macro_f1'] for r in records.values()],.19,label=mode)
    ax.set_xticks(x,list(records),rotation=15); ax.set_ylim(0,1.05); ax.set_ylabel('Macro F1'); ax.legend(); fig.tight_layout(); fig.savefig(out/'robustness.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6)); cm=np.array(records[winner]['test']['clean']['confusion_matrix']); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(6),CLASSES,rotation=35,ha='right'); ax.set_yticks(range(6),CLASSES); ax.set(xlabel='Predicted',ylabel='True',title=winner)
    for i in range(6):
        for j in range(6): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(list(records),[r['cpu_ms_per_image'] for r in records.values()]); ax.tick_params(axis='x',rotation=15); ax.set_ylabel('CPU ms/image (model only)'); fig.tight_layout(); fig.savefig(out/'latency.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(CLASSES,[result['counts'][c] for c in CLASSES]); ax.tick_params(axis='x',rotation=25); ax.set_ylabel('Images'); fig.tight_layout(); fig.savefig(out/'class_counts.png',dpi=150); plt.close(fig)
    yy,pp=predict(fitted[winner],DataLoader(Images(rows,te,args.size),batch_size=args.batch)); wrong=[(i,a,b) for i,a,b in zip(te,yy,pp) if a!=b][:12]
    if wrong:
        fig,axes=plt.subplots(3,4,figsize=(10,7));
        for ax in axes.flat: ax.axis('off')
        for ax,(i,a,b) in zip(axes.flat,wrong): ax.imshow(rows[i][2],cmap='gray'); ax.set_title(f'{CLASSES[a]} → {CLASSES[b]}',fontsize=8)
        fig.tight_layout(); fig.savefig(out/'errors.png',dpi=150); plt.close(fig)
    torch.save({'model':next(c[1] for c in configs if c[0]==winner),'state_dict':fitted[winner].state_dict(),'size':args.size,'classes':CLASSES},out/'best.pt')
    
    # Visualise test predictions from the selected model
    model = fitted[winner]
    model.eval()

    rng = np.random.default_rng(args.seed)
    selected = []

    # Select three test images from each defect category
    for c in range(len(CLASSES)):
        candidates = [i for i in te if rows[i][1] == c]
        selected.extend(
            rng.choice(candidates, size=3, replace=False)
        )

    dataset = Images(rows, selected, args.size)
    fig, axes = plt.subplots(6, 3, figsize=(12, 19))

    with torch.inference_mode():
        for ax, i, j in zip(
            axes.flat, selected, range(len(selected))
        ):
            x, actual = dataset[j]

            probabilities = torch.softmax(
                model(x.unsqueeze(0)), dim=1
            )

            confidence, predicted = probabilities.max(dim=1)

            predicted = predicted.item()
            confidence = confidence.item() * 100

            correct = predicted == actual

            ax.imshow(rows[i][2], cmap='gray')

            ax.set_title(
                f"Actual: {CLASSES[actual]}\n"
                f"Predicted: {CLASSES[predicted]}\n"
                f"Confidence: {confidence:.1f}%",
                color='green' if correct else 'red',
                fontsize=10
            )

            ax.axis('off')

    fig.suptitle(
        f"Surface Defect Classification - {winner}",
        fontsize=18
    )

    fig.tight_layout()
    fig.savefig(
        out / 'predictions.png',
        dpi=150,
        bbox_inches='tight'
    )
    plt.close(fig)

    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--demo',action='store_true'); p.add_argument('--out',default='results/neu'); p.add_argument('--epochs',type=int,default=5); p.add_argument('--size',type=int,default=96); p.add_argument('--batch',type=int,default=32); p.add_argument('--seed',type=int,default=42); p.add_argument('--tune',action='store_true'); p.add_argument('--all-models',action='store_true'); a=p.parse_args()
    if not a.demo and not a.data: p.error('provide --data or --demo')
    run(a)
