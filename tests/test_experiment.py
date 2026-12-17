import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import category, synthetic, load, perturb, build, metrics, Images
from PIL import Image
import numpy as np
import torch

def test_categories():
    assert category(Path('train/images/rolled-in_scale/abc.jpg'))=='rolled_in_scale'
    assert category(Path('Cr_1.bmp'))=='crazing'
    assert category(Path('Sc1.bmp'))=='scratches'

def test_loader(tmp_path):
    rows,_=synthetic(2)
    for i,(_,c,a) in enumerate(rows):
        from experiment import CLASSES
        p=tmp_path/CLASSES[c]; p.mkdir(exist_ok=True); Image.fromarray(a).save(p/f'{i}.png')
    Image.fromarray(rows[0][2]).save(tmp_path/'crazing'/'duplicate.png')
    r,b=load(tmp_path); assert len(r)==12 and len(b)==1

def test_perturbation():
    a=Image.fromarray(np.full((32,32),128,dtype='uint8'))
    assert np.asarray(perturb(a,'dark',1)).mean()<128
    assert np.array_equal(np.array(perturb(a,'noise',1)),np.array(perturb(a,'noise',1)))

def test_models():
    torch.set_num_threads(2)
    for n in ['cnn','resnet18','mobilenet']:
        m=build(n,False).eval(); assert m(torch.zeros(2,3,96,96)).shape==(2,6)

def test_metrics():
    m=metrics(np.arange(6),np.arange(6)); assert m['macro_f1']==1 and m['accuracy']==1
