from __future__ import annotations
import json, random
from pathlib import Path
import cv2
import numpy as np

CLASSES = ['healthy', 'leaf_spot', 'powdery_mildew']


def handcrafted_features(image: np.ndarray) -> np.ndarray:
    """Compact color + texture descriptor for the classical kNN baseline."""
    img = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Creative improvement: combine HSV histograms with simple texture statistics.
    # Color alone can confuse yellow lighting with disease, so texture adds a second cue.
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean, std = float(gray.mean()), float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 70, 140)
    edge_density = float(np.count_nonzero(edges) / edges.size)
    return np.concatenate([hist, np.array([mean/255, std/128, np.log1p(lap_var)/10, edge_density], np.float32)])


def load_split(folder: Path):
    X, y, paths = [], [], []
    for label, name in enumerate(CLASSES):
        class_dir = folder / name
        if not class_dir.exists():
            continue
        for p in sorted(class_dir.glob('*')):
            if p.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp'}:
                continue
            im = cv2.imread(str(p))
            if im is not None:
                X.append(handcrafted_features(im)); y.append(label); paths.append(p)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), paths


def _make_synthetic_leaf(label: int, seed: int) -> np.ndarray:
    """Generate illustrative shapes for a smoke-test; never used as real training data."""
    rng = np.random.default_rng(seed)
    img = np.full((240, 320, 3), (42, 48, 42), np.uint8)
    pts = np.array([[160, 25], [235, 100], [190, 210], [130, 210], [85, 100]], np.int32)
    cv2.fillPoly(img, [pts], (45, 135, 55))
    cv2.polylines(img, [pts], True, (25, 95, 35), 3)
    cv2.line(img, (160, 25), (160, 210), (170, 190, 130), 2)
    for y in range(65, 190, 28):
        cv2.line(img, (160, y), (125, y-16), (125, 170, 105), 1)
        cv2.line(img, (160, y), (195, y-16), (125, 170, 105), 1)
    if label == 1:
        for _ in range(18):
            x, y = int(rng.integers(112, 208)), int(rng.integers(65, 195))
            cv2.circle(img, (x, y), int(rng.integers(3, 8)), (25, 45, 180), -1)
    elif label == 2:
        for _ in range(35):
            x, y = int(rng.integers(105, 215)), int(rng.integers(55, 200))
            cv2.circle(img, (x, y), int(rng.integers(2, 5)), (205, 215, 220), -1)
    noise = rng.normal(0, 3, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def run_demo(root: Path):
    out = root / 'output'; out.mkdir(exist_ok=True)
    # This deterministic synthetic demo checks feature extraction and kNN wiring only.
    # It is deliberately labelled synthetic; it is NOT evidence of real disease accuracy.
    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
    except ImportError as e:
        raise RuntimeError('Install requirements first: pip install -r requirements.txt') from e
    train_x, train_y = [], []
    for c in range(3):
        for i in range(12):
            train_x.append(handcrafted_features(_make_synthetic_leaf(c, 100*c+i))); train_y.append(c)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3, weights='distance'))
    model.fit(train_x, train_y)
    sample = _make_synthetic_leaf(1, 999)
    pred = int(model.predict([handcrafted_features(sample)])[0])
    cv2.imwrite(str(out/'synthetic_demo_leaf.jpg'), sample)
    result = {'mode':'synthetic_smoke_test', 'warning':'Synthetic illustration only; not a real-world disease diagnosis or accuracy evaluation.',
              'predicted_demo_class':CLASSES[pred], 'classes':CLASSES,
              'creative_features':['HSV color histogram','grayscale texture statistics','Laplacian sharpness','Canny edge density']}
    (out/'demo_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


def _dataset_check(root: Path):
    train = root/'data'/'train'; test = root/'data'/'test'
    if not train.exists():
        raise FileNotFoundError('Dataset missing. See README.md: place class folders under data/train and data/test.')
    return train, test


def train_models(root: Path):
    train_dir, _ = _dataset_check(root)
    X, y, _ = load_split(train_dir)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        raise ValueError('Need images from at least two class folders in data/train.')
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    import joblib
    classical = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights='distance'))
    classical.fit(X, y)
    (root/'output').mkdir(exist_ok=True)
    joblib.dump(classical, root/'output'/'classical_knn.joblib')
    (root/'output'/'classical_metadata.json').write_text(json.dumps({'classes':CLASSES, 'feature_length':int(X.shape[1])}, indent=2))
    print(f'Classical kNN trained on {len(y)} real dataset images.')
    # Transfer learning: freeze pretrained MobileNetV3-Small features; train only new classifier head.
    # This follows the catalog's frozen-backbone + new-head requirement and keeps training practical.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms
    tfm = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                              transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    ds = datasets.ImageFolder(str(train_dir), transform=tfm)
    if len(ds.classes) < 2: raise ValueError('ImageFolder needs at least two class folders.')
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    net = models.mobilenet_v3_small(weights=weights)
    for p in net.features.parameters(): p.requires_grad = False
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(ds.classes))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net.to(device)
    opt = torch.optim.Adam(net.classifier.parameters(), lr=1e-3); loss_fn = nn.CrossEntropyLoss()
    epochs = 5
    for epoch in range(epochs):
        net.train(); total = correct = loss_sum = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(); logits = net(images); loss = loss_fn(logits, labels); loss.backward(); opt.step()
            loss_sum += loss.item()*labels.size(0); correct += (logits.argmax(1)==labels).sum().item(); total += labels.size(0)
        print(f'Epoch {epoch+1}/{epochs} - loss={loss_sum/total:.4f}, train_acc={correct/total:.3f}')
    torch.save({'state_dict':net.state_dict(), 'classes':ds.classes}, root/'output'/'mobilenet_leaf_classifier.pth')
    print('Saved transfer-learning CNN. Pretrained weights require internet on first run.')


def evaluate_models(root: Path):
    _, test_dir = _dataset_check(root)
    X, y, paths = load_split(test_dir)
    if len(y) == 0: raise ValueError('No test images found. See README.md for folder layout.')
    import joblib
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    model_path = root/'output'/'classical_knn.joblib'
    if not model_path.exists(): raise FileNotFoundError('Run python main.py --train first.')
    model = joblib.load(model_path); pred = model.predict(X)
    report = {'model':'classical_kNN', 'test_images':len(y), 'accuracy':float(accuracy_score(y,pred)),
              'classification_report':classification_report(y,pred,labels=list(range(len(CLASSES))),target_names=CLASSES,zero_division=0,output_dict=True),
              'confusion_matrix':confusion_matrix(y,pred,labels=list(range(len(CLASSES)))).tolist()}
    (root/'output'/'evaluation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'accuracy':report['accuracy'], 'test_images':len(y), 'confusion_matrix':report['confusion_matrix']}, indent=2))


def predict_image(root: Path, image_path: Path):
    import torch
    from torch import nn
    from torchvision import models, transforms
    import joblib
    if not image_path.exists(): raise FileNotFoundError(image_path)
    ckpt_path = root/'output'/'mobilenet_leaf_classifier.pth'
    if not ckpt_path.exists(): raise FileNotFoundError('Train first: python main.py --train')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    classes = ckpt['classes']; net = models.mobilenet_v3_small(weights=None)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(classes)); net.load_state_dict(ckpt['state_dict']); net.eval()
    tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    from PIL import Image
    with Image.open(image_path).convert('RGB') as im: x = tfm(im).unsqueeze(0)
    with torch.no_grad(): probs = torch.softmax(net(x), dim=1)[0]
    confidence, idx = probs.max(0); threshold = 0.60
    # Creative safety improvement: abstain on low-confidence predictions rather than forcing a label.
    label = classes[int(idx)] if float(confidence) >= threshold else 'uncertain — manual review recommended'
    result = {'image':str(image_path), 'prediction':label, 'confidence':float(confidence), 'threshold':threshold,
              'class_probabilities':{classes[i]:float(probs[i]) for i in range(len(classes))},
              'note':'Educational classifier only; not a substitute for agronomist diagnosis.'}
    print(json.dumps(result, indent=2))
