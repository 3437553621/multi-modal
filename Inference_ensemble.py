import argparse
import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset.data_loader import MultiModalDataset
from models.multi_resnet18 import MultiModalNet


def load_checkpoints(args):
    checkpoints = args.checkpoints or [
        "logs/fold0/best_model.pth",
        "logs/fold1/best_model.pth",
        "logs/fold2/best_model.pth",
        "logs/fold3/best_model.pth",
        "logs/fold4/best_model.pth",
    ]
    return [ckpt for ckpt in checkpoints if os.path.exists(ckpt)]


def run_ensemble(args):
    valid_checkpoints = load_checkpoints(args)
    if not valid_checkpoints:
        print("No checkpoint files were found. Please pass --checkpoints or place weights under logs/fold*/.")
        return

    print(f"Found {len(valid_checkpoints)} checkpoints. Running ensemble inference...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for ckpt_path in valid_checkpoints:
        print(f"Loading checkpoint: {ckpt_path}")
        model = MultiModalNet(num_classes=13)
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        models.append(model)

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = MultiModalDataset(root=args.root, transform=transform_test, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch, shuffle=False, num_workers=0)

    results = []
    with torch.no_grad():
        for x_c, x_d, x_ir, fnames in tqdm(test_loader, desc="Ensemble inference"):
            x_c, x_d, x_ir = x_c.to(device), x_d.to(device), x_ir.to(device)
            x_c_flip = torch.flip(x_c, dims=[3])
            x_d_flip = torch.flip(x_d, dims=[3])
            x_ir_flip = torch.flip(x_ir, dims=[3])

            avg_probs = torch.zeros(x_c.size(0), 13, device=device)
            for model in models:
                prob_normal = F.softmax(model(x_c, x_d, x_ir), dim=1)
                prob_flip = F.softmax(model(x_c_flip, x_d_flip, x_ir_flip), dim=1)
                avg_probs += (prob_normal + prob_flip) / 2

            avg_probs /= len(models)
            preds = torch.max(avg_probs, 1)[1].cpu().numpy()
            for fname, pred in zip(fnames, preds):
                results.append((fname, pred))

    df = pd.DataFrame(results, columns=["filename", "label_pred"])
    if len(df) != 1000:
        print(f"Warning: expected 1000 predictions, but got {len(df)}.")

    df.to_csv(args.save, index=False)
    print(f"Saved predictions to {args.save}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="MMC/test_1k", help="Path to the test set")
    parser.add_argument("--checkpoints", nargs="*", default=None, help="List of checkpoint paths")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--save", type=str, default="submission.csv", help="Output CSV path")
    args = parser.parse_args()

    run_ensemble(args)
