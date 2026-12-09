"""Image preprocessing, PCA dimensionality reduction, and classical feature extraction."""

import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


def extract_raw_pixels(X: np.ndarray) -> np.ndarray:
    """Flatten uint8 images (N, 32, 32, 3) to float32 [0, 1] vectors (N, 3072)."""
    return (X.astype(np.float32) / 255.0).reshape(len(X), -1)


def extract_handcrafted_features(X: np.ndarray, desc: str = "Extracting HOG+Color+LBP") -> np.ndarray:
    """Extract concatenated HOG + HSV color histogram + uniform LBP features per image."""
    features = []
    for img in tqdm(X, desc=desc, leave=False):
        gray = rgb2gray(img)
        hsv = rgb2hsv(img)

        # 1. HOG: local edge/shape structure (324 dims for 32x32 with 8x8 cells)
        hog_feat = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )

        # 2. HSV Color Histograms: global color distribution (48 dims)
        color_hist = np.concatenate([
            np.histogram(hsv[:, :, c], bins=16, range=(0.0, 1.0), density=True)[0]
            for c in range(3)
        ])

        # 3. Uniform LBP: micro-texture (10 dims)
        gray_u8 = (gray * 255).astype(np.uint8)
        lbp = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)

        features.append(np.concatenate([hog_feat, color_hist, lbp_hist]))

    return np.asarray(features, dtype=np.float32)


class FeaturePipeline:
    """Fits scaling and optional PCA strictly on training data to prevent leakage."""

    def __init__(self, use_pca: bool = False, pca_variance: float = 0.95, random_state: int = 42):
        self.scaler = StandardScaler()
        self.use_pca = use_pca
        self.pca = PCA(n_components=pca_variance, random_state=random_state) if use_pca else None

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X_train)
        if self.use_pca:
            return self.pca.fit_transform(X_scaled)
        return X_scaled

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        if self.use_pca:
            return self.pca.transform(X_scaled)
        return X_scaled
