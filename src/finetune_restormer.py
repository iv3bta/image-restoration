"""Fine-tunes the pretrained Restormer (grayscale denoising) on our four kinds of damage.

Training pairs are made on the fly: a random crop of a clean image gets a random mix of
noise, motion blur, scratches and missing regions; the model learns to give back the clean crop.
Real pairs from the film scans (damaged -> expert restoration) are mixed in.
Only the train part of each dataset is used (src/splits.py); every --val-every iterations the
model is scored on the validation part and the best one is kept.

Usage:  python src/finetune_restormer.py [--iters 5000] [--batch 4] [--patch 128]
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr

import damage
import splits
from test_restormer import denoise, load_model

ROOT = Path(__file__).resolve().parent.parent


def random_damage(clean, rng):
    img = clean
    if rng.random() < 0.5:
        img = damage.blur(img, rng, damage.motion_psf(int(rng.choice([5, 7, 9, 11]))), sigma=0)
    if rng.random() < 0.5:
        img = damage.scratches(img, rng, count=int(rng.integers(1, 5)))[0]
    if rng.random() < 0.3:
        img = damage.holes(img, rng, count=int(rng.integers(1, 3)))[0]
    if rng.random() < 0.2:
        img = damage.salt_pepper(img, rng, amount=float(rng.uniform(0.01, 0.05)))
    if rng.random() < 0.7:
        img = damage.gaussian_noise(img, rng, sigma=float(rng.uniform(5, 50)))
    return img


def random_crop(images, size, rng):
    h, w = images[0].shape
    y, x = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return [im[y:y + size, x:x + size] for im in images]


def load_gray(path, scale=1.0):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img


def make_batch(clean_images, film_pairs, batch, patch, rng):
    inputs, targets = [], []
    for _ in range(batch):
        if film_pairs and rng.random() < 0.25:  # real damage
            damaged, restored = random_crop(film_pairs[int(rng.integers(len(film_pairs)))], patch, rng)
        else:  # synthetic damage
            restored = random_crop([clean_images[int(rng.integers(len(clean_images)))]], patch, rng)[0]
            damaged = random_damage(restored, rng)
        inputs.append(damaged)
        targets.append(restored)
    to_tensor = lambda x: torch.from_numpy(np.stack(x)).float()[:, None] / 255.0
    return to_tensor(inputs), to_tensor(targets)


def center_crop(images, size):
    h, w = images[0].shape
    y, x = max((h - size) // 2, 0), max((w - size) // 2, 0)
    return [im[y:y + size, x:x + size] for im in images]


def validation_set(size=256):
    """Fixed (damaged, clean) centre crops of the validation part; damage seeded per image."""
    pairs = []
    for i, f in enumerate(splits.div2k_files("val") + splits.bsd68_files("val")):
        clean = center_crop([load_gray(f, 0.5 if "DIV2K" in str(f) else 1.0)], size)[0]
        pairs.append((random_damage(clean, np.random.default_rng(2000 + i)), clean))
    for damaged, restored in splits.film_pairs("val"):
        pairs.append(tuple(center_crop([load_gray(damaged, 0.5), load_gray(restored, 0.5)], 2 * size)))
    return pairs


def validate(model, pairs):
    model.eval()
    score = np.mean([psnr(clean, denoise(model, damaged / 255.0), data_range=255) for damaged, clean in pairs])
    model.train()
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--out", default=ROOT / "models/restormer_finetuned.pth", help="best model on the validation set")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    clean_images = [load_gray(f, 0.5) for f in splits.div2k_files("train")] + [load_gray(f) for f in splits.bsd68_files("train")]
    film_pairs = [[load_gray(d, 0.5), load_gray(r, 0.5)] for d, r in splits.film_pairs("train")]
    val_pairs = validation_set()
    print(f"train: {len(clean_images)} clean images, {len(film_pairs)} film pairs | validation: {len(val_pairs)} crops | device {device}")

    model = load_model(ROOT / "models/gaussian_gray_denoising_blind.pth").to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.iters, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, best_it = validate(model, val_pairs), 0
    print(f"validation PSNR before fine-tuning: {best:.2f} dB", flush=True)
    start = time.time()
    for it in range(1, args.iters + 1):
        x, y = make_batch(clean_images, film_pairs, args.batch, args.patch, rng)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            loss = torch.nn.functional.l1_loss(model(x), y)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if it % 100 == 0 or it == args.iters:
            print(f"iter {it}/{args.iters}  loss {loss.item():.4f}  {(time.time() - start) / it:.2f} s/iter", flush=True)
        if it % args.val_every == 0 or it == args.iters:
            score = validate(model, val_pairs)
            if score > best:
                best, best_it = score, it
                torch.save({"params": model.state_dict()}, args.out)
            print(f"  validation PSNR {score:.2f} dB (best {best:.2f} dB at iter {best_it})", flush=True)

    print(f"best model: iter {best_it}, validation PSNR {best:.2f} dB -> {args.out}")


if __name__ == "__main__":
    main()
