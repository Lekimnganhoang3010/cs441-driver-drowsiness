"""Phase 2 environment check (run once before training).

    python scripts/check_env.py

Checks: PyTorch + Apple GPU (mps), MobileNetV3 ImageNet weights load (downloads ~20 MB once),
data/eye and data/mouth folders load with ImageFolder, and how fast a batch runs on this machine.
"""
import sys
import time

from config import DATA


def main():
    ok = True
    try:
        import torch
        import torchvision
        from torchvision import datasets, models, transforms
    except ImportError as e:
        sys.exit(f"[FAIL] {e}. Run: conda activate cs441 && pip install torch torchvision")
    print(f"[ok]   torch {torch.__version__}, torchvision {torchvision.__version__}")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[ok]   Apple GPU (mps) available -> training will use it")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[ok]   CUDA GPU available")
    else:
        device = torch.device("cpu")
        print("[warn] no GPU found -> CPU only (frozen features OK, fine-tuning will be slow)")

    # data folders
    tf = transforms.Compose([transforms.ToTensor()])
    for part in ("eye", "mouth"):
        for subset in ("train", "val"):
            d = DATA / part / subset
            if not d.exists():
                print(f"[FAIL] missing {d} -- unzip data_crops.zip in the repo folder"); ok = False; continue
            ds = datasets.ImageFolder(d, transform=tf)
            counts = {c: 0 for c in ds.classes}
            for _, y in ds.samples:
                counts[ds.classes[y]] += 1
            print(f"[ok]   {part}/{subset}: {len(ds):>6} images  {counts}")
    if not ok:
        sys.exit(1)

    # model
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = models.mobilenet_v3_large(weights=w).to(device).eval()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[ok]   MobileNetV3-Large loaded ({n:.1f}M params)")

    # speed: one batch of real eye crops, ImageNet preprocessing
    pre = w.transforms()
    ds = datasets.ImageFolder(DATA / "eye" / "val", transform=pre)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)
    x, _ = next(iter(loader))
    x = x.to(device)
    with torch.no_grad():
        model(x)                                   # warm-up
        if device.type == "mps":
            torch.mps.synchronize()
        t = time.time()
        for _ in range(3):
            feats = model.avgpool(model.features(x)).flatten(1)
        if device.type == "mps":
            torch.mps.synchronize()
    dt = (time.time() - t) / 3
    n_eye = sum(len(datasets.ImageFolder(DATA / "eye" / s).samples) for s in ("train", "val"))
    print(f"[ok]   feature vector size {feats.shape[1]}; {dt*1000:.0f} ms per batch of 64 "
          f"-> ~{n_eye / 64 * dt / 60:.1f} min to extract all {n_eye} eye crops (plus image loading)")
    print("\nAll checks passed. Next: frozen feature extraction (step 3).")


if __name__ == "__main__":
    main()
