# SSL-for-histopathological-cancer-detection

This project aims to apply contrastive Self-Supervised learning to detection of cancer in histopathological images of size 96x96. It highlights the differences of SSL with a baseline of similar architecture but no pretraining. 

## Motivation
Medical histopathological cancer images have a big disadvantage. The amount of labelled data is sparse and becomes a bottle-neck for ML models to train on. However, there are lots of images which are unlabelled. This is where we come across Contrastive Self-supervised Learning. Contrastive SSL trains on images by creating latent vectors of each image and increasing the similarity between similar images and pushing apart dissimilar ones. Similar images are made by changing the original image in a certain aspect.

## Dataset
The Dataset details are given below:
- Dataset Used : PatchCamelyon
- Each Image : 96 x 96 image of a patch of cells
- test file : 58k images
- train file : 220k images

```Implementation details:```
- Training Set: 58k test_file images + 80k train_file images
- Linear Eval Set: 70k train_file images
- Eval Set: 70k train_file images

## Approach 
The Project use SimCLR using NTXent Loss to increase similarity between similar images. A MLP is put on top of this to process the representations and give a single logit output. 

### Phase 1: SimCLR Pretraining 
The SimCLR model consists of a Resnet18 model with a few changes.
- Replaced the default 7×7, stride=2 stem convolution with a 3×3, stride=1 convolution so spatial resolution is preserved early on
- Removed the initial maxpool downsampling layer to prevent shrinking small feature maps too quickly
- Removed the final 1,000-class linear layer so the model outputs a 512-dimensional feature embedding 

```Training details:```
- Train set : 138k images [96 x 96 patches]
- Optimizer : AdamW
- Learning Rate : 5e-5
- Weight Decay : 1e-5
- Loss Function : NTXent Loss
- Batch Size : 64
- Epochs : 2
- temperature(tau) : 0.5

- The pytorch dataset class returns the original image and the image after some data augmentations.

```Important details```
- The Encoder outputs two vectors h and z.
- The loss function uses z.
- Whereas h is passed to all the downstream tasks.
- h is computed using the whole Resnet18 architecture with the above changes.
- z is computed by using h as an input to a MLP [512 -> 512 -> 128].

```Data Augmentations```
- Color Jitter
- Horizontal and Vertical Image flips
- Gaussian Blurr


```NTXent Loss function details```
- loss function for a pair:

$$\ell_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

- loss function for a mini-batch :

$$\mathcal{L} = \frac{1}{2N} \sum_{k=1}^{N} \left[ \ell(2k-1, 2k) + \ell(2k, 2k-1) \right]$$

where :

* $\text{sim}(u, v) = \frac{u^\top v}{\|u\| \|v\|}$ is the cosine similarity between two L2-normalized vectors.
* $z_i, z_j$ are the projected representations of a positive pair (two augmented views of the same sample).
* $N$ is the batch size (resulting in $2N$ augmented views).
* $\tau$ is the temperature scaling parameter.
* $\mathbb{1}_{[k \neq i]} \in \{0, 1\}$ is an indicator function evaluating to $1$ iff $k \neq i$.


### Phase 2: Label-Efficiency evaluation 
- We train the MLP on top of the SSL Encoder by freezing the weights of the Encoder and training the MLP by using different percentages of number of labelled data. 
- We use a Dataset class in pytorch that has a parameter p which sets the percentage of labels used.
- We plot the efficiency curves of the Model trained at different label percentages on different metrics.

```Top MLP details```
- The layers are [512 - 64 - 1] with ReLU.
- Optimizer : AdamW
- Loss Function : BCEWithLogitsLoss
- Learning Rate : 1e-5
- Weight Decay : 1e-4
- Epochs : 5
- Batch Size : 64
- Label percents ; [1, 5, 10, 100]


```Metrics Documented:```
- Accuracy
- F1-Score [threshold = 0.5]
- ECE [bins =10]
- Specificity [threshold = 0.5]
- Recall [threshold = 0.5]
- AUC-ROC


### Phase 3: Calibration and Interpretability
```Calibration and Reliability Diagrams```
- Model Calibration is measured using ECE measurement with 10bins.
- Reliability Diagrams have been made for both training and testing data.
- The Resultant images are in the Results section.
```Interpretability: GradCAM```
- GradCAM traces gradients of a layer using pytorch hooks and then makes a heatmap using weighted average of feature maps using the gradients as weights.
- The regions having higher values interpret as regions which made the model decide the label of the image.
- The heatmaps are present in the Results section.


## Project structure
The file structure is as follows:
```text
SSL-for-histopathological-cancer-detection/
├── notebooks/
├── scripts/
|       ├── run_analysis.py
|       ├── run_baseline.py
|       ├── run_eval.py
|       ├── run_head.py
|       └── run_ssl.py
├── src/
|    ├── config.py
|    ├── data_augmentations.py
|    ├── data.py
|    ├── eval.py
|    ├── gradcam.py
|    ├── loss_fnc.py
|    ├── metrics.py
|    ├── models.py
|    ├── plots.py
|    ├── train_head.py
|    ├── train_ssl.py
|    ├── tsne.py
|    └── utils.py
├── .gitignore
├── README.md
└── requirements.txt

```

## Setup and Installation 


## How to run  

## Results
- All metrics are on a held-out set of ~70k labeled patches that were never used for pretraining or head training.
- The SSL Encoder is frozen and only the classification head is trained.
- The supervised baseline is the same RestNet18 architecture trained on 100% labels.
- All runs use a single seed [42].

### Summary

- With only **1% of the labels (~700 images)**, the SSL model reaches **AUC 0.84**, about 90% of the supervised baseline trained on 100% of the labels (0.93).
- At 5% of the labels, SSL reaches a slightly higher **F1 (0.72 vs 0.69)** than the supervised baseline, though the supervised model has the higher AUC.
- At 100% of the labels, the SSL head is about **7× better calibrated** (ECE 0.026 vs 0.176). This advantage shrinks with fewer labels and disappears at 1%.
- The supervised baseline has the best ranking performance (AUC 0.93).

### Efficiency Curve

| Model | Labels | AUC | F1 | Sensitivity | Specificity | Accuracy | ECE |
|---|---|---|---|---|---|---|---|
| SSL + head | 1% | 0.839 | 0.375 | 0.238 | 0.979 | 0.686 | 0.199 |
| SSL + head | 5% | 0.856 | 0.717 | 0.649 | 0.891 | 0.793 | 0.127 |
| SSL + head | 10% | 0.852 | 0.718 | 0.652 | 0.884 | 0.789 | 0.099 |
| SSL + head | 100% | 0.869 | 0.732 | 0.677 | 0.882 | 0.799 | 0.026 |
| Supervised | 100% | 0.933 | 0.691 | 0.537 | 0.988 | 0.805 | 0.176 |


| ![AUC vs label fraction](outputs/efficiency_AUC-ROC.png) | ![F1 vs label fraction](outputs/efficiency_F1_Score.png) | ![ECE vs label fraction](outputs/efficiency_ECE.png) |
|---|---|---|

The remaining curves (sensitivity, specificity, accuracy) are in `results/`.

**Observations**
- SSL performance saturates early: AUC goes from 0.839 at 1% to 0.869 at 100%, so most of the value comes from the pretrained features, not the number of labels.
- F1 at 1% labels (0.375) is low because the head is under-trained on ~700 images and predicts the positive class rarely at the 0.5 threshold.
- The supervised baseline has high specificity (0.988) but low sensitivity (0.537). It under-calls tumors at the 0.5 threshold, which is why its F1 trails despite the highest AUC.


### Calibration [Reliability Diagram]

| SSL, 100% labels | Supervised, 100% labels |
|---|---|
| ![](outputs/Reliability-curve_p100_eval_data.png) | ![](outputs/Baseline_Reliability-curve_p100_eval_data.png) |

ECE uses 10 equal-width bins. The SSL head tracks the diagonal closely (ECE 0.026). The supervised baseline is miscalibrated (ECE 0.176). Part of this gap may come from the baseline's short training (5 epochs), and frozen features with a small head tend to be well calibrated in general.


### Embedding Visualisation [t-SNE]

![](outputs/tsne.png)

- The image showcases t-sne visualisations of both the h and z embeddings.
- The h and z embeddings are prodcued by the SSL encoder.
- h is 512-d and z is 128-d.
- t-SNE visualises them in 2-d with different classes having different colours.
- This helps us visualise how clustered similar images are.

### Grad-CAM
| Cancer cell not present [y=0] | Cancer cell present [y=1] |
|---|---|
|![](outputs/Grad-CAM_1.png)|![](outputs/Grad-CAM_0.png)|
|![](outputs/Grad-CAM_2.png)|![](outputs/Grad-CAM_3.png)|

- The GradCAM uses Pytorch hooks to get the gradients of the last conv layer of the ResNet18 architecture of the SSL Encoder.
- It then takes a weighted sum of the feature maps and then it creates a heatmap.
- The heatmap showcases and gives us an interpretable heatmap of which parts of the image prompted the model to give that particular label.


## Discussion 
## Limitations
## Scope changes
## Reproducibility
## Future Work
## References