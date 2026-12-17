import argparse

import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("ckpt", help="Path to the saved .pt file")
p.add_argument("--out", default="training_losses.xlsx", help="Output Excel file")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
history = ckpt["history"]

# Keep only the series we care about (and 'step' for reference)
keep = ["step", "loss", "loss_data", "loss_uv"]
data = {k: history[k] for k in keep if k in history}

df = pd.DataFrame(data)
df.to_excel(args.out, index=False)

print(df.head())
print(f"\nSaved {len(df)} rows to {args.out}")