# CAPTCHA-Scope — Member 2 Deliverables
## Preprocessing, Augmentation & UI/API handoff

This package is prepared against the supplied `captcha_subset.zip`.

### Dataset facts verified from the supplied archive
- 45,000 grayscale PNG images.
- `train.csv`: 36,000 rows; `val.csv`: 4,500; `test.csv`: 4,500.
- Text length 4–8 characters, exactly balanced by length in each split.
- Character vocabulary in `meta.json`: 62 symbols.
- No duplicate labels within a split and no label overlap across the three splits.
- Images have variable source dimensions. The proposal specifies model input H=32, W=256.

### Package contents
- `preprocessing/preprocessing.py`: raw, Gaussian blur, CLAHE contrast enhancement, adaptive thresholding, normalization, aspect-preserving resize/padding.
- `augmentation/augmentation.py`: conservative rotation/translation, brightness/contrast and Gaussian noise.
- `dataset_adapter.py`: optional PyTorch adapter to test the transforms with the supplied CSV files.
- `experiments/make_visual_comparison.py`: creates a visual grid for sample images.
- `documentation/MEMBER2_REPORT.md`: role, method, caveats and integration notes.
- `experiments/dataset_audit.csv` and `experiments/dataset_audit.json`: audit of the provided split metadata.

### Setup
Unzip the supplied dataset to a folder, for example `data/captcha_subset/`, so it contains:
```
data/captcha_subset/
  train.csv
  val.csv
  test.csv
  meta.json
  images/
```
Install dependencies:
```
pip install -r requirements.txt
```

### Generate visual comparisons
Run from this package folder:
```
python experiments/make_visual_comparison.py --data-root data/captcha_subset --count 8
```
Output is saved to `experiments/visuals/preprocessing_augmentation_grid.png`.

### Use preprocessing
```python
from preprocessing.preprocessing import preprocess_path
image_32x256 = preprocess_path("data/captcha_subset/images/020486.png", method="clahe")
```
Supported methods: `raw`, `gaussian`, `clahe`, `adaptive_threshold`.

### Use augmentation
```python
import cv2
import numpy as np
from augmentation.augmentation import augment_image

image = cv2.imread("path/to/image.png", cv2.IMREAD_GRAYSCALE)
augmented = augment_image(image, rng=np.random.default_rng(42))
```
Keep the original label unchanged only when the transformed image remains fully readable.

### PyTorch adapter
```python
from dataset_adapter import CaptchaImageDataset
train_ds = CaptchaImageDataset(
    root="data/captcha_subset",
    split="train",
    preprocessing="raw",
    augment=True
)
image_tensor, label = train_ds[0]  # [1, 32, 256], float32 [0,1]
```
Use augmentation for training only. Validation and test should be deterministic and unaugmented.

### Important experimental rule
Do not assume that preprocessing improves OCR. The source images are synthetic grayscale images and some operations can erase thin strokes or merge nearby characters. Compare each variant by training/evaluating the same model with the same split and settings. Keep `raw` as the baseline.

The package does not claim OCR accuracy improvements. Character Accuracy, Exact Match, CER and inference latency require inference from the trained CRNN; those results must be filled in after Members 3/4 provide model checkpoints or prediction outputs.
