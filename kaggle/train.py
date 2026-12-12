import os, json, time, csv, random, shutil
from fnmatch import fnmatch
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# ======================= SETTINGS (change only these) =======================
STUDENT_ID = 'FA23-BCS-058'   # your roll number
MODE = 'train'                # 'train' = normal. 'bench' = only time 1 GPU vs 2 GPUs
QUICK_TEST = False            # True = tiny 2-minute test run (results go to a separate folder)
EPOCHS_FIRST = 16             # first run: 15 to 20 epochs
EPOCHS_RETRAIN = 5            # every later run
IMG_SIZE = 224
BATCH_PER_GPU = 64            # lower to 32 if you get 'CUDA out of memory'
EXTRA_FROM_TRAIN = 30000      # old images mixed into every retrain
SEED = 42
# ============================================================================

IN, OUT = Path('/kaggle/input'), Path('/kaggle/working')
OUTDIR = OUT / 'quick_test' if QUICK_TEST else OUT
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RESIZE = round(IMG_SIZE * 256 / 224)


def find_food():
    """Find the real Food-101 folder and ignore junk __MACOSX folders."""
    for root, dirs, files in os.walk(IN):
        if 'images' in dirs and (Path(root) / 'meta' / 'classes.txt').exists():
            return Path(root)
        dirs[:] = [d for d in dirs if d not in ('images', '__MACOSX')]
    raise SystemExit('Food-101 not found under /kaggle/input. Did you add dansbecker/food-101 as input?')


def find_all(pattern):
    hits = []
    for root, dirs, files in os.walk(IN):
        dirs[:] = [d for d in dirs if d not in ('images', 'meta', '__MACOSX')]
        hits += [Path(root) / f for f in files if fnmatch(f, pattern)]
    return sorted(hits)


def must_find(pattern):
    hits = find_all(pattern)
    if not hits:
        raise SystemExit(f'{pattern} not found under /kaggle/input. Did you add your own datasets as input?')
    return hits[-1]


train_tf = transforms.Compose([transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([transforms.Resize(RESIZE), transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Food(Dataset):
    def __init__(self, items, tf, img_dir):
        self.items, self.tf, self.img_dir = items, tf, img_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        img = Image.open(self.img_dir / (iid + '.jpg')).convert('RGB')
        return self.tf(img), y


def make_loader(items, tf, img_dir, n_gpus, train, bs=None):
    bs = bs or BATCH_PER_GPU * max(1, n_gpus)
    return DataLoader(Food(items, tf, img_dir), batch_size=bs, shuffle=train, drop_last=train,
                      num_workers=4, pin_memory=True, persistent_workers=True)


def build(n_classes, state=None):
    m = models.resnet50(weights=None if state else models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    if state:
        m.load_state_dict(state)
    return m


def run_epochs(model, loader, epochs, lr, n_gpus):
    model.cuda()
    net = nn.DataParallel(model, device_ids=list(range(n_gpus))) if n_gpus > 1 else model
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda')
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    times = []
    for ep in range(epochs):
        net.train(); t0 = time.time(); tot = n = 0
        for x, y in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = crit(net(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        times.append(time.time() - t0)
        print(f'epoch {ep + 1}/{epochs}  loss {tot / n:.4f}  time {times[-1]:.1f}s', flush=True)
    return times


@torch.no_grad()
def evaluate(model, loader, n_gpus):
    net = nn.DataParallel(model, device_ids=list(range(n_gpus))) if n_gpus > 1 else model
    net.cuda().eval(); ok = n = 0
    for x, y in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            pred = net(x.cuda()).argmax(1).cpu()
        ok += (pred == y).sum().item(); n += len(y)
    return ok / n


def main():
    random.seed(SEED); torch.manual_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    print('GPU COUNT:', n_gpus, [torch.cuda.get_device_name(i) for i in range(n_gpus)], flush=True)
    if n_gpus == 0:
        raise SystemExit('No GPU found. In Session options choose Accelerator: GPU T4 x2.')
    food = find_food(); img_dir = food / 'images'
    print('Food-101 folder:', food, flush=True)
    classes = sorted(l.strip() for l in open(food / 'meta' / 'classes.txt') if l.strip())
    c2i = {c: i for i, c in enumerate(classes)}

    def items_from(path):
        ids = [l.strip() for l in open(path) if l.strip()]
        return ids, [(i, c2i[i.split('/')[0]]) for i in ids]

    train_ids, train_items = items_from(must_find('split_train.txt'))
    test_ids, test_items = items_from(must_find('split_test.txt'))
    print('train images:', len(train_items), ' test images:', len(test_items), flush=True)

    if MODE == 'bench':
        sub, res = random.Random(0).sample(train_items, 20000), {}
        for g in (1, 2):
            if g > n_gpus:
                continue
            for rep in range(2):   # pass 1 warms the file cache, pass 2 is the one we report
                t = run_epochs(build(len(classes)), make_loader(sub, train_tf, img_dir, g, True), 1, 3e-4, g)[0]
            res[f'{g}_gpu_seconds_per_epoch_on_20000_images'] = round(t, 1)
        if len(res) == 2:
            a, b = res.values()
            res['speedup_2gpu_vs_1gpu'] = round(a / b, 2)
        json.dump(res, open(OUTDIR / 'bench.json', 'w'), indent=1)
        print('BENCH RESULT:', res)
        return

    if QUICK_TEST:
        train_items = random.sample(train_items, 2000)
        test_items = random.sample(test_items, 1000)
        print('QUICK TEST: tiny data, 1 epoch. Results go to', OUTDIR, flush=True)
    epochs_first = 1 if QUICK_TEST else EPOCHS_FIRST
    epochs_retrain = 1 if QUICK_TEST else EPOCHS_RETRAIN

    ckpt = find_all('model.pt'); prev = find_all('metrics.json')
    first = not ckpt
    t0 = time.time()
    if first:
        print('FIRST RUN: training from ImageNet weights', flush=True)
        batch_name = 'none'
        model = build(len(classes))
        run_epochs(model, make_loader(train_items, train_tf, img_dir, n_gpus, True), epochs_first, 3e-4, n_gpus)
    else:
        print('RETRAIN: loading', ckpt[-1], flush=True)
        model = build(len(classes), torch.load(ckpt[-1], map_location='cpu'))
        csv_path = must_find('batch_*.csv')
        batch_name = csv_path.stem
        rows = [(r['image_id'].strip(), r['label'].strip()) for r in csv.DictReader(open(csv_path))]
        batch = [(i, c2i[l]) for i, l in rows if l in c2i and (img_dir / (i + '.jpg')).exists()]
        extra = random.Random().sample(train_items, min(EXTRA_FROM_TRAIN, len(train_items)))
        print('batch file:', batch_name, ' rows used:', len(batch), 'of', len(rows), ' + old images:', len(extra), flush=True)
        run_epochs(model, make_loader(batch + extra, train_tf, img_dir, n_gpus, True), epochs_retrain, 5e-5, n_gpus)
    minutes = round((time.time() - t0) / 60, 1)

    acc = evaluate(model, make_loader(test_items, eval_tf, img_dir, n_gpus, False, bs=128), n_gpus)
    print('TEST ACCURACY:', acc, flush=True)
    if first or not prev:
        gpus, train_minutes = n_gpus, minutes
    else:   # keep the values of the first full training run
        old = json.load(open(prev[-1])); gpus, train_minutes = old['gpus'], old['train_minutes']
    metrics = {'accuracy': acc, 'model_version': 'build-0' if first else 'pending',
               'trained_on_batch': batch_name, 'gpus': gpus, 'train_minutes': train_minutes,
               'student_id': STUDENT_ID, 'img_size': IMG_SIZE, 'classes': classes}
    json.dump(metrics, open(OUTDIR / 'metrics.json', 'w'))
    torch.save(model.state_dict(), OUTDIR / 'model.pt')
    if first and not QUICK_TEST:   # 200 test images to check /predict later
        sdir = OUTDIR / 'sample200'; sdir.mkdir(exist_ok=True)
        for iid in random.Random(1).sample(test_ids, 200):
            shutil.copy(img_dir / (iid + '.jpg'), sdir / (iid.replace('/', '__') + '.jpg'))
    print('DONE. training minutes:', minutes, flush=True)


if __name__ == "__main__":
    main()
