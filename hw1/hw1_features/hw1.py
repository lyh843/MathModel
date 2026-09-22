"""Compare 20 RGB feature maps (at most 15 dimensions), using CPU float64 ridge."""
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'hw1'
OUTPUT = ROOT / 'results'
LAM, SEED = 0.01, 2026
TO_TENSOR = transforms.PILToTensor()
# name, family, Gaussian centers, Gaussian width, description
CONFIGS = [
    ('linear4', 'linear', (), 0, '常数 + RGB'),
    ('poly10', 'poly10', (), 0, 'RGB 二次多项式'),
    ('poly14', 'poly14', (), 0, '原有 14 维多项式基线'),
    ('extrema6', 'extrema6', (), 0, '常数 + RGB + 最小值 + 最大值'),
    ('extrema9', 'extrema9', (), 0, '极值 6 维 + 最小值平方、最大值平方、极值乘积'),
    ('extrema12', 'extrema12', (), 0, '极值 9 维 + RGB 各自乘极差'),
    ('poly_extrema12', 'poly_extrema12', (), 0, '二次多项式 + 最小值、最大值'),
    ('poly_extrema15', 'poly_extrema15', (), 0, '二次多项式 + 极值及其二次项'),
    ('gauss7_s015', 'gauss', (0.5,), 0.15, '每通道 1 个高斯基，宽度 0.15'),
    ('gauss7_s030', 'gauss', (0.5,), 0.30, '每通道 1 个高斯基，宽度 0.30'),
    ('gauss10_s015', 'gauss', (0.25, 0.75), 0.15, '每通道 2 个高斯基，宽度 0.15'),
    ('gauss10_s030', 'gauss', (0.25, 0.75), 0.30, '每通道 2 个高斯基，宽度 0.30'),
    ('gauss13_s010', 'gauss', (0.2, 0.5, 0.8), 0.10, '每通道 3 个高斯基，宽度 0.10'),
    ('gauss13_s020', 'gauss', (0.2, 0.5, 0.8), 0.20, '每通道 3 个高斯基，宽度 0.20'),
    ('gauss13_s035', 'gauss', (0.2, 0.5, 0.8), 0.35, '每通道 3 个高斯基，宽度 0.35'),
    ('mean_gauss7', 'mean_gauss', (0.2, 0.5, 0.8), 0.20, 'RGB 均值上的 3 个高斯基'),
    ('gauss_extrema15', 'gauss_extrema', (0.2, 0.5, 0.8), 0.20, '高斯 13 维 + 最小值、最大值'),
    ('absdiff7', 'absdiff', (), 0, '常数 + RGB + 三组通道绝对差'),
    ('hinge13', 'hinge', (), 0, '每通道 3 个折线基，节点 0.25、0.5、0.75'),
    ('power13', 'power', (), 0, '每通道增加 0.5、1.5、2 次幂'),
]


def features(rgb, config):
    _, family, centers, sigma, _ = config
    r, g, b = rgb
    terms = [torch.ones_like(r), r, g, b]
    if family.startswith('poly'):
        terms += [r*g, r*b, g*b, r*r, g*g, b*b]
        if family == 'poly14':
            terms += [r**3, g**3, b**3, r*g*b]
    if 'extrema' in family:
        low, high = rgb.amin(0), rgb.amax(0)
        # Gaussian/extrema combines these terms after constructing Gaussian bases.
        if family != 'gauss_extrema':
            terms += [low, high]
        if family in ('extrema9', 'extrema12', 'poly_extrema15'):
            terms += [low*low, high*high, low*high]
        if family == 'extrema12':
            terms += [c*(high-low) for c in rgb]
    if 'gauss' in family:
        channels = [rgb.mean(0)] if family == 'mean_gauss' else rgb
        terms += [torch.exp(-0.5*((c-mu)/sigma)**2) for c in channels for mu in centers]
        if family == 'gauss_extrema':
            terms += [low, high]
    if family == 'absdiff':
        terms += [(r-g).abs(), (r-b).abs(), (g-b).abs()]
    if family == 'hinge':
        terms += [(c-knot).clamp_min(0) for c in rgb for knot in (0.25, 0.5, 0.75)]
    if family == 'power':
        terms += [c**power for c in rgb for power in (0.5, 1.5, 2)]
    return torch.stack(terms)


def solve(x, y):
    return torch.linalg.solve(x @ x.T + LAM*torch.eye(x.shape[0], dtype=x.dtype), x @ y.T)


def pixels(prediction):
    return prediction.clamp(0, 1).mul(255).round().to(torch.uint8)


def self_check():
    rgb = torch.tensor([[0, 0.2, 0.5, 1], [0.5, 0.8, 0.5, 0], [1, 0.4, 0.5, 0.7]], dtype=torch.float64)
    torch.testing.assert_close(features(rgb, CONFIGS[3])[4:], torch.stack([rgb.amin(0), rgb.amax(0)]))
    torch.testing.assert_close(features(rgb, CONFIGS[8])[4:, 2], torch.ones(3, dtype=rgb.dtype))
    assert pixels(torch.tensor([-1., 0., 0.5, 1., 2.])).tolist() == [0, 0, 128, 255, 255]
    for config in CONFIGS:
        x = features(rgb, config)
        assert 4 <= x.shape[0] <= 15 and x.shape[1] == 4 and torch.isfinite(x).all()
        w = solve(x, rgb).requires_grad_()
        objective = (w.T @ x - rgb).square().sum() + LAM*w.square().sum()
        assert torch.autograd.grad(objective, w)[0].abs().max().item() < 1e-10
    print('PASS: extrema, Gaussian peaks, pixel conversion, and ridge stationary points', flush=True)


def save_prediction(w, x, size, path):
    predicted = pixels(w.T @ x)
    transforms.ToPILImage()(predicted.reshape(3, size[1], size[0])).save(path)
    with Image.open(path) as image:
        reloaded = TO_TENSOR(image).flatten(1)
    assert torch.equal(predicted, reloaded), path
    return reloaded.double()


def main():
    torch.set_num_threads(2)
    self_check()
    OUTPUT.mkdir(exist_ok=True)
    images = [Image.open(DATA / name).convert('RGB') for name in ('img1_input.png', 'img1_output.png', 'img2_input.png')]
    assert images[0].size == images[1].size
    rgb, y, test_rgb = [TO_TENSOR(im).flatten(1).double()/255 for im in images]
    target = TO_TENSOR(images[1]).flatten(1).double()
    indices = torch.randperm(y.shape[1], generator=torch.Generator().manual_seed(SEED))
    fit_idx, val_idx = indices[:int(0.8*y.shape[1])], indices[int(0.8*y.shape[1]):]
    rows = []
    for config in CONFIGS:
        start = time.perf_counter()
        name, family, centers, sigma, description = config
        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)
        x = features(rgb, config)
        validation_w = solve(x[:, fit_idx], y[:, fit_idx])
        val_error = (pixels(validation_w.T @ x[:, val_idx]).double()-target[:, val_idx]).abs().mean().item()
        w = solve(x, y)
        assert torch.isfinite(w).all()
        prediction = save_prediction(w, x, images[0].size, folder / 'img1_predicted.png')
        error = (prediction-target).abs().mean().item()
        raw_error = ((w.T @ x)*255-target).abs().mean().item()
        save_prediction(w, features(test_rgb, config), images[2].size, folder / 'img2_predicted.png')
        torch.save(dict(W=w, validation_W=validation_w, config=config, lam=LAM, seed=SEED, dtype='float64'), folder / 'weights.pt')
        row = dict(name=name, dim=x.shape[0], description=description, sigma=sigma, centers=json.dumps(centers),
                   lam=LAM, pixel_error=error, val_pixel_error=val_error, raw_pixel_error=raw_error,
                   seconds=time.perf_counter()-start)
        rows.append(row)
        with (ROOT / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(f'{name:20s} d={x.shape[0]:2d} pixel-error={error:.6f} val={val_error:.6f}', flush=True)
    best = min(rows, key=lambda row: row['val_pixel_error'])
    summary = dict(best_by_validation=best, selection='minimum val_pixel_error; all models then refit on all img1 pixels',
                   seed=SEED, lam=LAM, dtype='float64', device='cpu', fit_pixels=len(fit_idx), val_pixels=len(val_idx),
                   python=platform.python_version(), torch=torch.__version__,
                   input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('img*_*.png') if p.name in ('img1_input.png', 'img1_output.png', 'img2_input.png')})
    (ROOT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for image_name in ('img1', 'img2'):
        sheet = Image.new('RGB', (4*320, 6*285), 'white')
        draw = ImageDraw.Draw(sheet)
        entries = [('input', DATA / f'{image_name}_input.png')]
        if image_name == 'img1':
            entries.append(('target', DATA / 'img1_output.png'))
        entries += [(f"{r['name']} | img1 MAE {r['pixel_error']:.4f}", OUTPUT / r['name'] / f'{image_name}_predicted.png') for r in sorted(rows, key=lambda r: r['val_pixel_error'])]
        for i, (label, path) in enumerate(entries):
            col, row = i % 4, i // 4
            with Image.open(path) as im:
                thumbnail = ImageOps.contain(im, (312, 252))
            sheet.paste(thumbnail, (col*320+4, row*285+24))
            draw.text((col*320+4, row*285+5), label, fill='black')
        sheet.save(ROOT / f'{image_name}_comparison.jpg', quality=92)
    print(f"Best by validation: {best['name']}; final pixel-error={best['pixel_error']:.6f}", flush=True)


if __name__ == '__main__':
    main()
