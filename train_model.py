import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LABELS = (
    'circle', 'triangle', 'square', 'zigzag', 'heart', 'tree', 'flower', 'star', 'moon',
    'apple', 'guitar', 'banana', 'bicycle', 'bird', 'butterfly', 'car', 'cat', 'cloud',
    'coffee cup', 'dog', 'envelope', 'fish', 'house', 'key', 'leaf', 'mushroom', 'pizza',
    'rainbow', 'smiley face', 'sun', 'umbrella', 'airplane',
)
OTHER = ('chair', 'shoe', 'pencil', 'sailboat', 'hand', 'snake', 'ice cream', 'book')
PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / '.training'
CACHE = ROOT / 'ink-training-data'
BASE = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
TRAIN, VALID, TEST = 2800, 300, 300


def fetch(label):
    destination = CACHE / f'{label}.npy'
    if destination.exists():
        return np.load(destination)
    count = TRAIN + VALID + TEST
    if label == 'heart':
        images = draw_hearts(count)
        np.save(destination, images)
        return images
    size = count * 784 + 512
    # Bitmap files are uncompressed uint8 arrays with a small NumPy header.
    request = Request(BASE + quote(label) + '.npy?ink-relay=bitmap-v1', headers={'Range': f'bytes=0-{size - 1}'})
    with urlopen(request, timeout=30) as response:
        stream = io.BytesIO(response.read(size))
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError(f'Unexpected format for {label}: {version}')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape[1:] != (784,) or fortran or dtype != np.uint8:
        raise ValueError(f'Unexpected array layout for {label}')
    images = np.frombuffer(stream.read(count * 784), dtype=np.uint8).reshape(count, 28, 28)
    np.save(destination, images)
    return images


def draw_hearts(count):
    rng = np.random.default_rng(7421)
    axis = np.arange(28, dtype=np.float32) + .5
    x, y = np.meshgrid(axis, axis)
    grid = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
    options = np.asarray([
        [[0, -.36], [-.36, -1.05], [-1.03, -.99], [-1, -.38], [-.96, .19], [-.47, .69], [0, 1],
         [.48, .72], [1.01, .14], [1, -.4], [1.01, -1.01], [.35, -.95], [0, -.36]],
        [[0, -.12], [-.22, -1.15], [-1, -1.08], [-1, -.4], [-.98, .09], [-.43, .8], [0, 1],
         [.23, .76], [1, .29], [1, -.33], [1.06, -.96], [.5, -1.1], [0, -.12]],
    ])
    t = np.linspace(0, 1, 17)[:, None]
    basis = np.concatenate(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3), axis=1)
    drawings = []
    for index in range(count):
        controls = options[index % len(options)] + rng.normal(0, .115, (13, 2))
        controls[-1] = controls[0]
        path = np.concatenate([basis @ controls[i:i + 4] for i in range(0, 12, 3)])
        path *= [rng.uniform(.86, 1.18), rng.uniform(.86, 1.18)]
        path = (path - (path.min(0) + path.max(0)) / 2) * (rng.uniform(21.8, 24.7) / np.ptp(path, axis=0).max())
        path += [14, 14]
        path += np.sin(np.arange(len(path))[:, None] * [.6, .7]) * rng.uniform(.05, .38)
        radius = rng.uniform(.65, 1.28)
        nearest = np.min(((grid - path[None]) ** 2).sum(axis=-1), axis=1) ** .5
        drawings.append(np.uint8(np.clip(radius + .5 - nearest, 0, 1) * 255))
    return np.stack(drawings).reshape(-1, 28, 28)


def draw_rounded_trees(count):
    rng = np.random.default_rng(725)
    x, y = np.meshgrid(np.arange(28, dtype=np.float32) + .5, np.arange(28, dtype=np.float32) + .5)
    grid = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
    drawings = []
    for _ in range(count):
        gap = rng.choice([0, rng.uniform(.26, 1.05)], p=[.25, .75])
        angle = np.linspace(np.pi / 2 + gap, 5 * np.pi / 2 - gap, 95)
        radial = 1 + rng.uniform(.035, .23) * np.sin(rng.integers(3, 8) * angle + rng.uniform(0, 6.28))
        radial += rng.uniform(.02, .12) * np.cos(3 * angle + rng.uniform(0, 6.28))
        canopy = np.stack((np.cos(angle) * radial, np.sin(angle) * radial * rng.uniform(.68, 1.04)), axis=-1)
        floor = rng.uniform(1.15, 1.81)
        drift = rng.uniform(-.3, .3)
        fork = rng.uniform(.12, .63)
        left = np.array([[drift - .10, floor], [-.12, .95], [-.20, fork], [-rng.uniform(.27, .76), rng.uniform(-.23, .37)]])
        right = np.array([[drift + rng.uniform(.12, .30), floor], [.13, .96], [.15, fork], [rng.uniform(.31, .78), rng.uniform(-.26, .41)]])
        if rng.random() < .34:
            left = left[:3]
        if rng.random() < .33:
            right = np.vstack((right, [rng.uniform(.39, .78), rng.uniform(-.3, .29)]))
        branches = [left, right]
        if rng.random() < .64:
            branches.append(np.array([[rng.uniform(-.22, .22), rng.uniform(.34, .68)], [rng.uniform(-.25, .20), .13], [rng.uniform(-.37, .48), rng.uniform(-.43, -.12)]]))
        if rng.random() < .25:
            branches.append(np.stack((np.linspace(left[0, 0], right[0, 0], 3), np.full(3, floor)), axis=-1))
        for branch in branches:
            branch += rng.normal(0, .04, branch.shape)
        samples = [canopy]
        for branch in branches:
            for start, end in zip(branch, branch[1:]):
                samples.append(np.linspace(start, end, 28))
        path = np.concatenate(samples)
        path *= [rng.uniform(.89, 1.21), 1]
        path = (path - (path.min(0) + path.max(0)) / 2) * (rng.uniform(22, 24.7) / np.ptp(path, axis=0).max()) + 14
        radius = rng.uniform(.60, 1.14)
        nearest = np.min(((grid - path[None]) ** 2).sum(axis=-1), axis=1) ** .5
        drawings.append(np.uint8(np.clip(radius + .5 - nearest, 0, 1) * 255))
    return np.stack(drawings).reshape(-1, 28, 28)


class InkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList((nn.Conv2d(1, 12, 3, padding=1), nn.Conv2d(12, 20, 3, padding=1), nn.Conv2d(20, 32, 3, padding=1)))
        self.out = nn.Linear(32 * 3 * 3, len(LABELS) + 1)

    def forward(self, images):
        for layer in self.layers:
            images = F.max_pool2d(F.relu(layer(images)), 2)
        return self.out(images.flatten(1))


def split(images, start, length):
    data, labels = [], []
    for index, label in enumerate(LABELS):
        data.append(images[label][start:start + length])
        labels.extend([index] * length)
    for label in OTHER:
        rate = length // len(OTHER)
        data.append(images[label][start:start + rate])
        labels.extend([len(LABELS)] * rate)
    return torch.from_numpy(np.concatenate(data)[:, None]), torch.tensor(labels)


def augment(batch):
    count = len(batch)
    swing = torch.rand((count, 5)) - .5
    angle = swing[:, 0] * .55
    zoom = 1 + swing[:, 1] * .24
    theta = torch.zeros((count, 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos() * zoom
    theta[:, 0, 1] = angle.sin() * zoom
    theta[:, 1, 0] = -theta[:, 0, 1]
    theta[:, 0, 2] = swing[:, 2] * .17
    theta[:, 1, 2] = swing[:, 3] * .17
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    changed = F.grid_sample(batch, grid, align_corners=False)
    # The browser pen and the dataset use slightly different line widths.
    thick = F.max_pool2d(changed, 3, 1, 1)
    return torch.lerp(changed, thick, (swing[:, 4] + .5).view(-1, 1, 1, 1) * .38)


@torch.inference_mode()
def evaluate(model, data):
    images, labels = data
    logits = torch.cat([model(part.float().div_(255)) for part in images.split(256)])
    guesses = logits.topk(3, dim=1).indices
    top = guesses[:, 0].eq(labels)
    return {
        'top1': round(top.float().mean().item(), 4),
        'top3': round(guesses.eq(labels[:, None]).any(dim=1).float().mean().item(), 4),
        'by_class': {name: round(top[labels == index].float().mean().item(), 3)
                     for index, name in enumerate((*LABELS, 'other'))},
    }


def main(epochs, refine_trees):
    CACHE.mkdir(exist_ok=True)
    torch.manual_seed(490)
    torch.set_num_threads(3)
    with ThreadPoolExecutor(max_workers=10) as pool:
        names = (*LABELS, *OTHER)
        images = dict(zip(names, pool.map(fetch, names)))
    train, train_labels = split(images, 0, TRAIN)
    valid = split(images, TRAIN, VALID)
    test = split(images, TRAIN + VALID, TEST)
    print(f'Loaded {len(train):,} training images and {len(test[0]):,} held-out test images', flush=True)
    model = InkNet()
    checkpoint = ROOT / ('ink-net-tree-best.pt' if refine_trees else 'ink-net-best.pt')
    if refine_trees:
        model.load_state_dict(torch.load(ROOT / 'ink-net-best.pt', weights_only=True))
        tree_cache = CACHE / 'generated-rounded-trees.npy'
        if not tree_cache.exists():
            np.save(tree_cache, draw_rounded_trees(3700))
        generated = torch.from_numpy(np.load(tree_cache)[:, None])
        train = torch.cat((train, generated))
        train_labels = torch.cat((train_labels, torch.full((len(generated),), LABELS.index('tree'))))
        print(f'Added {len(generated):,} procedurally generated rounded trees for training only', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00135 if refine_trees else .003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.00042)
    best = 0
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(train)).split(192):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(augment(train[batch].float().div_(255)))
            loss = F.cross_entropy(prediction, train_labels[batch])
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        accuracy = evaluate(model, valid)['top1']
        print(f'Epoch {epoch + 1}/{epochs}, validation top-1 {accuracy:.1%}', flush=True)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    metrics = evaluate(model, test)
    print(json.dumps(metrics, indent=2), flush=True)
    values = np.concatenate([parameter.detach().numpy().reshape(-1) for parameter in model.parameters()])
    encoded = base64.b64encode(values.astype('<f4').tobytes()).decode('ascii')
    (PROJECT / 'ink-net.json').write_text(json.dumps({'labels': [*LABELS, 'other'], 'weights': encoded, 'metrics': metrics}), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--refine-trees', action='store_true')
    args = parser.parse_args()
    main(args.epochs, args.refine_trees)
