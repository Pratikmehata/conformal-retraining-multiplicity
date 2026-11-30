# Cell 2: model + training code
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def load(path):
    z = np.load(path)
    def im(k):
        a = z[k]
        if a.ndim == 3: a = a[..., None]
        return torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))  # uint8 NCHW
    y = lambda k: z[k].ravel().astype(np.int64)
    return im('train_images'), y('train_labels'), im('val_images'), y('val_labels'), im('test_images'), y('test_labels')

def to_float(xb):  # uint8 batch on device -> ImageNet-normalised float
    x = xb.float() / 255.0
    if x.shape[1] == 1: x = x.repeat(1, 3, 1, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def make_model(k, pretrained=True):
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, k)
    return m

def augment(x):
    B, dev = x.shape[0], x.device
    r = lambda: torch.rand(B, device=dev) - 0.5
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    ang = r() * 2 * (15 * np.pi / 180)
    sc = 1 + r() * 0.2
    tx, ty = r() * 0.2, r() * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)

@torch.no_grad()
def predict(model, X, dev, bs=256):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = to_float(X[i:i + bs].to(dev, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            out.append(F.softmax(model(xb).float(), 1).cpu())
    return torch.cat(out).numpy()

def train(seed, X, y, k, epochs, dev, pretrained=True, bs=128, lr=0.01):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(k, pretrained).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    yt = torch.from_numpy(y).to(dev)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb = augment(to_float(X[idx].to(dev, non_blocking=True))).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                loss = F.cross_entropy(model(xb), yt[idx.to(dev)])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    return model
