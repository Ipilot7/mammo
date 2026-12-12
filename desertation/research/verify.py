"""Run from project root: .venv/bin/python desertation/research/verify.py
Reproduces aggregate checks and a digital target test. Does not load model objects.
"""
from pathlib import Path
import hashlib
import json
import sys
import cv2
import numpy as np
import PIL

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mammo.preprocess import crop_breast
from mammo.screening import screening_image
from mammo.config import STORE_HEIGHT, IMAGE_HEIGHT, BIRADS_CLASSES


def read(path):
    return json.loads((ROOT / path).read_text())


def verify_reports():
    stage = read('reports/stage7_evaluation.json')
    extra = read('reports/detector_finetune_70_evaluation.json')
    for a in [stage['artifacts'][name] for name in ('classifier', 'screening', 'detector')] + [extra['candidate']]:
        p = ROOT / a['path']
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == a['sha256'] == Path(str(p)+'.sha256').read_text().split()[0]
        print(a['path'], h)
    test = stage['held_out_test']
    screen, branch = test['whole_breast_screening'], test['end_to_end']
    m = np.array(screen['confusion_rows_true_cols_pred'])
    n = int(m[:2].sum())
    pos = int(m[2:].sum())
    assert n == branch['healthy_images'] == 3616 and pos == 384
    assert m.trace()/m.sum() == screen['birads_acc']
    assert BIRADS_CLASSES == ['3','4','5']
    a = int(m[:2,2:].sum())
    v = round((1-screen['specificity'])*n)
    print('Argmax TP,FP; threshold TP,FP:', m[2:,2:].sum(), a, round(pos*screen['sensitivity']), v)
    for name,box in branch['false_boxes'].items():
        # The original log prints fractions to two decimals. Enumerate all possible counts.
        r = box['images_with_any_box_fraction']
        b = [i for i in range(n+1) if f'{i/n:.2f}' == f'{r:.2f}']
        low, high = max(a,min(b)), min(n,a+max(b))
        print(name,'box count range',min(b),max(b),'union',low,high,
              'specificity %',100*(1-high/n),100*(1-low/n),
              'at least verdict positive and overall <=2', max(0,v-high))
    for file in ['stage7-full-training.log','detector-finetune-70-heldout.log']:
        tail = (ROOT/'models/logs'/file).read_text(errors='replace').rsplit('BI-RADS confusion (rows=true, cols=pred):',1)[1]
        f = np.fromstring(tail.split('[[',1)[1].split(']]')[0].replace('[',' ').replace(']',' '),sep=' ',dtype=int).reshape(4,4)
        assert f.sum()==357
        if file.startswith('stage7'):
            assert f.tolist()==branch['birads_confusion_rows_true_cols_pred']
        print(file, 'empty, correct, other, agreement among nonempty %',
              f[:,0].sum(), f.trace(), f.sum()-f[:,0].sum()-f.trace(),100*f.trace()/f[:,1:].sum())


def paths(src):
    saved = np.asarray(crop_breast(src,STORE_HEIGHT)[0])
    for label, a in [('direct',src), ('via1536',saved)]:
        yield label+'_screen',np.asarray(screening_image(a))
        yield label+'_detect',np.asarray(crop_breast(a, IMAGE_HEIGHT)[0])


records = {}


def phantom(width,dx,dy):
    # Integer square targets on a flat field. Same centers for each target size.
    base = np.zeros((3518,2800),np.uint8)
    cv2.ellipse(base,(0,1759),(width,1500),0,0,360,96,-1)
    blank = dict(paths(base))
    print('offset',dx,dy,'semi-axis',width,'output H,W',[(k,b.shape) for k,b in blank.items()])
    for size in [1,2,4,8]:
        src = base.copy()
        for y in np.linspace(800+dy,2700+dy,7,dtype=int):
            for x in np.linspace(100+dx,900+dx,7,dtype=int):
                i,j = y-size//2,x-size//2
                assert np.all(src[i:i+size,j:j+size]==96)
                src[i:i+size,j:j+size] = 224
        for name,image in paths(src):
            diff = image.astype(int)-blank[name]
            assert diff.min()==0 and diff.max()<=128
            count,labels = cv2.connectedComponents((diff>0).astype('uint8'))
            assert count==50, (count,name)
            maxima = np.zeros(count,dtype=int)
            np.maximum.at(maxima,labels,diff)
            peaks = maxima[1:]*100/128
            records.setdefault((width,size,name),[]).append(peaks.mean())
            print(dx,dy,width,size,name,'mean min max %',*(round(float(i),3) for i in [peaks.mean(),peaks.min(),peaks.max()]))


if __name__ == '__main__':
    print(sys.version.split()[0], 'OpenCV',cv2.__version__,'NumPy',np.__version__,'Pillow',PIL.__version__)
    verify_reports()
    for w in [1300,2350]:
        for dx,dy in [(0,0),(1,2),(3,1),(5,4),(7,7)]:
            phantom(w,dx,dy)

    for key,values in records.items():
        print('summary',*key,'mean range of grid means',*(round(float(i),4) for i in [np.mean(values),min(values),max(values)]))
