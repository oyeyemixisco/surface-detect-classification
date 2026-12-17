# Surface Defect Classification

This project compares five model configurations for classifying six types of steel surface defects. The goal is to find a good balance between classification accuracy, resistance to poor image quality and CPU inference speed.

<img width="3238" height="2660" alt="image" src="https://github.com/user-attachments/assets/3301bcd2-66d4-4a2a-a07c-2310fd366fe2" />


## Dataset

The [NEU Surface Defect Database](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) was used. After excluding one image, 1,799 images remained: 1,079 for training, 360 for validation and 360 for testing. Images were resized to 96 × 96 and models were trained for five epochs.

## Classification examples

![Test predictions](results/neu/predictions.png)

Examples from the validation-selected ResNet-18 model, showing the actual class, predicted class and model score.

## Results

| Model | Validation F1 | Test accuracy | Test macro F1 | CPU ms/image |
|---|---:|---:|---:|---:|
| Baseline CNN | 82.06% | 79.72% | 80.13% | 0.58 |
| Augmented CNN | 82.45% | 81.11% | 81.41% | 0.81 |
| ResNet-18 | 93.31% | 91.11% | 91.00% | 6.42 |
| MobileNetV3-Small | 92.48% | 94.44% | 94.40% | 4.65 |
| CNN (lower LR) | 78.84% | 79.44% | 79.34% | 0.49 |

<img width="800" height="561" alt="image" src="https://github.com/user-attachments/assets/159df793-2a80-4b89-a776-e8dc2b33a9e8" />


### Test accuracy

```mermaid
xychart-beta
    title "Test accuracy (%)"
    x-axis ["CNN", "Augmented", "ResNet-18", "MobileNetV3", "Lower LR"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [79.72, 81.11, 91.11, 94.44, 79.44]
```

ResNet-18 was selected using validation macro F1 (93.31%). MobileNetV3-Small had the highest observed test accuracy (94.44%) and was about 28% faster than ResNet-18 in model-only CPU inference.

### Robustness

![Robustness comparison](results/neu/robustness.png)

Pretrained models handled blur and reduced illumination better than the small CNNs. Noise remained difficult for both. Augmentation and weighted loss slightly improved clean CNN accuracy but did not consistently improve robustness.

### Classification errors

![Confusion matrix](results/neu/confusion_matrix.png)

ResNet-18 confused 10 inclusion images with pitted surfaces and seven crazing images with patches.

<details>
<summary>More results: dataset distribution, misclassifications and inference speed</summary>

![Class distribution](results/neu/class_counts.png)

![Misclassified images](results/neu/errors.png)

![CPU inference time](results/neu/latency.png)

</details>

Full numerical results: [metrics.json](results/neu/metrics.json).

## Run locally

Download the dataset and extract it under `data/NEU`. Python 3.10 or 3.11 is recommended.

```bash
python -m pip install -r requirements.txt
python experiment.py --data data/NEU --out results/neu --epochs 5 --tune
python -m pytest -q
```

The same experiment is available in `demo.ipynb`. Pretrained weights download automatically. Keep raw data and model weights out of Git. Check the dataset terms before publishing sample images.

## Limitations

The experiment uses one data split and frozen pretrained backbones. Only known defect classes are covered; normal surfaces and unknown defects are not evaluated.
