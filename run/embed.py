import cv2
import numpy as np
import torch

# ImageNet colour statistics: DINOv2 was trained on images normalised this way
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# (width, height). Both must be multiples of 14, DINOv2's patch size.
SIZE = (224, 308)


def preprocess(img_bgr: np.ndarray) -> torch.Tensor:
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(img).permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)


class Embedder:
    def __init__(self, model_name: str = "dinov2_vits14", device: str = "cpu"):
        self.device = device
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(device)

    @torch.inference_mode()
    def embed(self, imgs: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Returns an (n, 384) array. Each row has length 1."""
        out = []
        for i in range(0, len(imgs), batch_size):
            batch = torch.stack([preprocess(im) for im in imgs[i:i + batch_size]])
            vecs = self.model(batch.to(self.device))
            vecs = torch.nn.functional.normalize(vecs, dim=1)
            out.append(vecs.cpu().numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    a = cv2.resize(rng.integers(0, 256, (11, 8, 3), dtype=np.uint8), (488, 680))
    b = cv2.resize(rng.integers(0, 256, (11, 8, 3), dtype=np.uint8), (488, 680))
    v = Embedder().embed([a, cv2.GaussianBlur(a, (9, 9), 0), b])
    print("shape:", v.shape)
    print("lengths:", np.linalg.norm(v, axis=1))
    print("a vs blurred a:", v[0] @ v[1])
    print("a vs b:", v[0] @ v[2])
