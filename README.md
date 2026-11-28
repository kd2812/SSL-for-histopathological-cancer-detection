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
### Efficiency Curve
### Calibration [Reliability Diagram]
### Embedding Visualisation [t-SNE]
### Grad-CAM

## Discussion 
## Limitations
## Scope changes
## Reproducibility
## Future Work
## References