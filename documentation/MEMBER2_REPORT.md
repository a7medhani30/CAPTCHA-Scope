# Member 2 Technical Report
## CAPTCHA-Scope: Preprocessing, Augmentation and UI/API Integration

### 1. Responsibility
Member 2 owns the OpenCV preprocessing experiments, label-preserving image augmentation, visual comparisons, and handoff of reusable image functions to the model/API and frontend teammates.

### 2. Input dataset inspection
The provided archive was inspected directly:
- 36,000 training, 4,500 validation and 4,500 test records (45,000 total).
- Each split contains 900 samples for each label length from 4 to 8 in validation/test, and 7,200 per length in training.
- The training split contains 12,000 samples in each of easy, medium and hard complexity.
- Labels are unique within each split and there is no label overlap between train, validation and test.
- Images are grayscale PNGs with variable original dimensions. The supplied metadata specifies 32x256 as the model canvas.

### 3. Preprocessing implemented
Four independent input variants are provided:
1. `raw`: baseline, no pixel enhancement.
2. `gaussian`: 3x3 Gaussian blur to test mild denoising.
3. `clahe`: local contrast enhancement.
4. `adaptive_threshold`: adaptive binarization.

`normalize_image` maps pixel values from [0,255] to [0,1]. `resize_and_pad` preserves aspect ratio, resizes to fit a 32x256 canvas, centers vertically and pads to the right with white pixels. This avoids stretching character shapes.

These variants are alternatives for ablation, not a sequence that should automatically be chained.

### 4. Augmentation implemented
The augmentation module can apply:
- Small rotation (default range ±3 degrees).
- Small horizontal/vertical translation (default up to 2.5%).
- Mild brightness and contrast variation.
- Low-level additive Gaussian noise.

The transformation preserves the image dimensions and does not edit the text label. However, a transform is only label-preserving if all characters remain visible and readable. Magnitudes should be reduced if edge characters are clipped or strokes become ambiguous.

### 5. Experiments and evidence
A visual comparison script is included. It creates a grid of the same sample images processed by each method plus an augmented example.

Recommended controlled experiment:
- Baseline: raw images, no augmentation.
- Preprocessing ablation: train/evaluate separately with raw, Gaussian, CLAHE and adaptive threshold.
- Augmentation ablation: compare raw-only training with raw + augmentation.
- Keep the same train/validation/test split, model architecture, optimizer, epochs and decoding method for fair comparison.
- Never augment validation or test data.
- Report Character Accuracy, Exact Match Accuracy, CER and inference latency from the trained model.

No OCR accuracy numbers are claimed in this deliverable because a trained model checkpoint/prediction file was not included with the supplied dataset archive.

### 6. Integration contract
Recommended function for API/model integration:
```python
from preprocessing.preprocessing import preprocess_path
img = preprocess_path(uploaded_image_path, method="raw")
```
It returns a grayscale `uint8` NumPy array of shape `(32, 256)`. Convert to float `[0,1]` and add batch/channel dimensions as required by the model.

For training:
```python
from augmentation.augmentation import augment_image
aug_img = augment_image(gray_image)
```
Keep the original label for the augmented image only if the text remains readable.

### 7. UI/API handoff
The frontend can show:
- Original uploaded CAPTCHA.
- Selected processed version.
- Predicted text returned by the inference endpoint.

The inference API should expose the preprocessing method as a controlled option or use the agreed model default. The UI should not display a confidence score unless the backend defines and returns a calibrated/meaningful score.

### 8. Pending from teammates
- Member 1: confirm final dataset folder path and any additional transforms already used in the DataLoader.
- Member 3: confirm exact tensor input convention (height/width order, pixel polarity, normalization and channel count).
- Member 4: provide inference endpoint contract and model prediction interface for integration.

### 9. Deliverables
- OpenCV preprocessing module.
- Augmentation module.
- Optional PyTorch dataset adapter.
- Visual comparison script.
- Dataset audit summary.
- This technical report.

### 10. Known limitations
- The visual comparison is qualitative; it does not prove OCR performance gains.
- The augmentation magnitudes are conservative starting defaults and should be validated on model performance.
- Confidence scores and OCR metrics require the trained model and its decoder.
