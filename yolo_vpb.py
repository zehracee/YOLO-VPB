import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

class VerticalPositionBias(nn.Module):

    def __init__(self, num_rows: int, scale_init: float = 0.01):
        super().__init__()
        self.bias  = nn.Parameter(torch.zeros(1, 1, num_rows, 1))
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        self._H    = num_rows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = x.shape[2]
        b = self.bias if H == self._H else nn.functional.interpolate(
            self.bias, size=(H, 1), mode="bilinear", align_corners=False
        )
        return x + self.scale * b

VPB_ROWS = {
    "p3": int(np.ceil(540 / 32)) * 32 // 8,   # 68
    "p4": int(np.ceil(540 / 32)) * 32 // 16,  # 34
    "p5": int(np.ceil(540 / 32)) * 32 // 32,  # 17
}


def inject_vpb(det_model: nn.Module, verbose: bool = False) -> int:

    layers = det_model.model
    device = next(det_model.parameters()).device
    n_before = sum(p.numel() for p in det_model.parameters())

    detect_idx = next(
        (i for i, l in enumerate(layers)
         if hasattr(l, "cv2") and hasattr(l, "cv3")
         and isinstance(getattr(l, "cv2", None), nn.ModuleList)),
        len(layers) - 1
    )

    det = layers[detect_idx]
    idxs = sorted([int(x) if int(x) >= 0 else len(layers)+int(x)
                   for x in det.f])
    pan = dict(zip(["p3", "p4", "p5"], idxs))

    if verbose:
        print(f"  Detect @ layer {detect_idx}  |  P3/P4/P5 = {idxs}")

    for level, idx in pan.items():
        orig = layers[idx]
        vpb  = VerticalPositionBias(VPB_ROWS[level]).to(device)
        seq  = nn.Sequential(orig, vpb)
        seq.f    = getattr(orig, "f",    -1)  
        seq.i    = getattr(orig, "i",    idx)
        seq.type = getattr(orig, "type", "")
        layers[idx] = seq
        if verbose:
            print(f"    {level.upper()} @ layer {idx}  +{VPB_ROWS[level]+1} params")

    n_added = sum(p.numel() for p in det_model.parameters()) - n_before
    if verbose:
        print(f"  Total: +{n_added} parameters")
    return n_added
class VPBDetectionTrainer(DetectionTrainer):

    verbose_first_fold: bool = True   
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        inject_vpb(model, verbose=type(self).verbose_first_fold)
        type(self).verbose_first_fold = False
        return model

def train_with_vpb(data_yaml: str, output_dir: str,
                   epochs: int = 150, imgsz: int = 1536):
    """Train YOLO-VPB on a single fold or full dataset."""
    VPBDetectionTrainer.verbose_first_fold = True
    model = YOLO("yolo26n.pt")
    model.train(
        data     = data_yaml,
        trainer  = VPBDetectionTrainer, 
        project  = output_dir,
        epochs   = epochs,
        imgsz    = imgsz,
        rect     = True,   
        batch    = 16,
        device   = 0,
        patience = 40,

    )


def verify_vpb_in_checkpoint(best_pt: str) -> bool:

    model = YOLO(best_pt)
    for layer in model.model.model:
        if isinstance(layer, nn.Sequential):
            for sub in layer:
                if isinstance(sub, VerticalPositionBias):
                    return True
    return False
if __name__ == "__main__":

    train_with_vpb(
           output_dir = "runs/yolo_vpb",
    )
