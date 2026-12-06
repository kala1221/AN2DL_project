# Blood Cell Classification with Transfer Learning

Homework 1 of the *Artificial Neural Networks and Deep Learning* course (Politecnico di Milano, 2024–2025): classify
96×96 microscope images of blood cells into **8 classes** with convolutional neural networks.

<p align="center">
  <img src="images/grad_cam.jpg" alt="Grad-CAM heatmaps on blood cell images" width="620"/>
  <br/><em>Grad-CAM on the fine-tuned model: the network looks at the nucleus and the cell, not at the background.</em>
</p>

## What we did

**1. Cleaning the dataset.** The provided training set has 13,759 images, but 1,806 of them are duplicates. Almost
all are copies of two out-of-distribution pictures that were planted in the data. We removed those, then 8 more exact
duplicates. That leaves **11,943 unique images**
([`Official Notebooks/Data_Loader.ipynb`](Official%20Notebooks/Data_Loader.ipynb)).

**2. Balancing and augmenting.**
- The classes are imbalanced, so we oversample the training split until every class has as many images as the
  largest one.
- We augment with **AugMix**, flips, 90° rotations and zoom ([KerasCV](https://keras.io/keras_cv/)). Some runs use
  **RandAugment** instead.
- Images are resized to the input size of the pretrained networks (224 or 299 pixels).

**3. Transfer learning, then fine-tuning.** Each model is built in two stages:
- We start from an ImageNet backbone with frozen weights, and train only a new dropout + softmax head on top.
- We then unfreeze the upper layers and fine-tune them with Adam at 10⁻⁴, with early stopping on validation accuracy.

We compared **MobileNetV3-Large**, **InceptionResNetV2** and **EfficientNetV2-B3**
([`Model Analysis/base_models_comparer.ipynb`](Model%20Analysis/base_models_comparer.ipynb)). The comparer looks at
confusion matrices, misclassified images, and where two models disagree.

**4. Interpretability.** We used **Grad-CAM** to check what the network looks at, especially on the images it gets
wrong ([`Official Notebooks/GRAD_CAM.ipynb`](Official%20Notebooks/GRAD_CAM.ipynb)).

## Results

These scores are on our own held-out stratified test split of the cleaned data: 2,391 images, never used for training.
The final course ranking was computed on Kaggle, on a separate hidden test set that we never had access to.

| Model | Test accuracy | Macro F1 |
|---|---|---|
| InceptionResNetV2, fine-tuned | 97.9% | 0.98 |
| EfficientNetV2-B3, fine-tuned | 97.9% | 0.98 |
| InceptionResNetV2, trained with RandAugment | 98.9% | 0.99 |

MobileNetV3-Large went from about 93% validation accuracy with transfer learning alone to 98.8% after fine-tuning.
Class 3 is the hardest: most remaining errors confuse it with classes 5 and 6.

<p align="center">
  <img src="images/confusion_matrix_test.png" alt="Confusion matrix on the test split" width="460"/>
  <br/><em>Confusion matrix on the test split, InceptionResNetV2 trained with RandAugment.</em>
</p>

## Repository layout

| Folder | Content |
|---|---|
| `Official Notebooks/` | The final pipeline: data cleaning, full training (MobileNetV3, AugMix), Grad-CAM. Includes the `model.py` wrapper used for submission. |
| `Data Analysis/` | Exploration of the duplicates and outliers, plus a split, balance and augment template. |
| `Training of Models/` | Training experiments with InceptionResNetV2 and different augmentation pipelines. |
| `Model Analysis/` | Side-by-side comparison of the models, and screenshots of test analytics. |

The dataset (`training_set.npz`) belongs to the course and is not included.

**Stack:** TensorFlow / Keras 3, KerasCV, scikit-learn, OpenCV, LIME. The notebooks were run on Google Colab with a GPU.

## Team

| Name | GitHub |
|---|---|
| Kalana Kalpitha Kalupahana | [kala1221](https://github.com/kala1221) |
| Noé Debrois | [NoeDebrois](https://github.com/NoeDebrois) |
| Samuele Caccavelli | [Samuele-Caccavelli](https://github.com/Samuele-Caccavelli) |
| Anan Wang | [Zanarkands](https://github.com/Zanarkands) |
