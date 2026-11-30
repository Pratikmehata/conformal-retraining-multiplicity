import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision

def load(path):
    z = np.load(path)
    def im(k):
        a = z[k]
        if a.ndim == 3: a = a[..., None]
        return torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))
    y = lambda k: z[k].ravel().astype(np.int64)
    return im('train_images'), y('train_labels'), im('val_images'), y('val_labels'), im('test_images'), y('test_labels')

def prep(x_uint8, dev):
    return ((x_uint8.float() / 255.0) - 0.5).div(0.5).to(dev)

def make_model(arch, c, k):
    if arch == 'resnet18':
        m = torchvision.models.resnet18(weights=None, num_classes=k)
        m.conv1 = nn.Conv2d(c, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    elif arch == 'densenet121':
        m = torchvision.models.densenet121(weights=None, num_classes=k)
        m.features.conv0 = nn.Conv2d(c, 64, 3, 1, 1, bias=False)  # small-image stem
        m.features.pool0 = nn.Identity()
    else:
        raise ValueError(arch)
    return m

def augment(x):
    B, dev = x.shape[0], x.device
    r = lambda: torch.rand(B, device=dev) - 0.5
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    ang = r() * 2 * (15 * np.pi / 180)
    sc = 1 + r() * 0.2
    tx, ty = r() * 0.2, r() * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)

@torch.no_grad()
def predict(model, x, dev):
    model.eval(); out = []
    for i in range(0, len(x), 1024):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            out.append(F.softmax(model(x[i:i + 1024]).float(), 1).cpu())
    return torch.cat(out).numpy()

def train(seed, xtr, ytr, k, epochs, dev, arch='resnet18', bs=128, lr=0.1):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(arch, xtr.shape[1], k).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * int(np.ceil(len(xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    yt = torch.from_numpy(ytr).to(dev)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(dev)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb, yb = augment(xtr[idx]), yt[idx]
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    return model
