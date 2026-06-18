import numpy as np
import os
import torch
import torch.nn as nn

class AttentionFusion(nn.Module):
    def __init__(self, feature_dim=1024):
        super(AttentionFusion, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(2048, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, rgb, flow):
        combined = torch.cat([rgb, flow], dim=1)  # shape (T,2048)
        alpha = self.attention(combined)          # shape (T,1024)
        fused = alpha * rgb + (1 - alpha) * flow
        return fused, alpha

def fuse_and_save(rgb_path, flow_path, out_path, device):
    rgb_feat = np.load(rgb_path)   # (T,1024)
    flow_feat = np.load(flow_path) # (T,1024)

    # If your flow is shorter by 1 frame, pad it
    if rgb_feat.shape != flow_feat.shape:
        flow_feat = np.concatenate([flow_feat, flow_feat[-1:]], axis=0)

    rgb = torch.tensor(rgb_feat, dtype=torch.float32).to(device)
    flow = torch.tensor(flow_feat, dtype=torch.float32).to(device)

    fusion_net = AttentionFusion().to(device)
    with torch.no_grad():  # we don't train here
        fused, alpha = fusion_net(rgb, flow)  # fused: (T,1024)

    # transpose to (1024, T) for your MS-TCN
    fused_np = fused.cpu().numpy().T
    np.save(out_path, fused_np)
    print(f"Fused feature saved to: {out_path}")

    # For debug: print average alpha
    avg_alpha = alpha.mean(dim=1).cpu().numpy()  # (T,)
    for t, a in enumerate(avg_alpha):
        print(f"Frame {t}: Avg attention on RGB = {a:.3f}")

RGB_DIR = 'D:/Vaibhav Hacker/Desktop/MTP/Dataset/pick_place/features_rgb/'
FLOW_DIR = 'D:/Vaibhav Hacker/Desktop/MTP/Dataset/pick_place/features_flow/'
FUSED_DIR = 'D:/Vaibhav Hacker/Desktop/MTP/Dataset/pick_place/features_fused/'

os.makedirs(FUSED_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for fname in os.listdir(RGB_DIR):
    if fname.endswith('.npy'):
        rgb_path = os.path.join(RGB_DIR, fname)
        flow_path = os.path.join(FLOW_DIR, fname)
        out_path = os.path.join(FUSED_DIR, fname)

        if os.path.exists(flow_path):
            fuse_and_save(rgb_path, flow_path, out_path, device)
        else:
            print(f"Flow file missing for {fname}")
