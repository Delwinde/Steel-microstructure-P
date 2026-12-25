# Steel Microstructure Classification Using Deep Learning and Streamlit

Final year project (2025), Department of Materials Engineering, Kwame Nkrumah University of Science and Technology (KNUST).

**Author:** Delwinde Yussif Sham-una  
**Supervisor:** Dr. Daniel Nframah Ampong

**Live demo:** https://steel-microstructure-p-v7hnxkhhfawtfayacqh57a.streamlit.app/

## Overview

Identifying steel microstructures by eye is slow and can be subjective. This project compares a from-scratch CNN with transfer learning (MobileNetV2 and VGG16) for classifying scanning electron microscope (SEM) images of ultrahigh carbon steel, and provides a Streamlit web app with downloadable HTML reports.

## Dataset

The images come from the Ultrahigh Carbon Steel Micrograph Database (UHCSDB), obtained through [Kaggle](https://www.kaggle.com/datasets/safi842/highcarbon-micrographs). The full collection has 961 micrographs; the notebook uses **598 images in 6 classes**, split 80/20 (478 training, 120 validation), stratified, with seed 42.

Classes: `network`, `pearlite`, `pearlite+spheroidite`, `pearlite+widmanstatten`, `spheroidite`, `spheroidite+widmanstatten`.

The dataset is not included in this repository.

## Results

| Model | Validation accuracy |
|---|---|
| Baseline CNN ¹ | 47.5% |
| CNN with dropout and early stopping | 57.5% |
| CNN with dropout, no early stopping | 70.8% |
| MobileNetV2 | 80.8% |
| VGG16 | 85.8% |
| VGG16, balanced class weights | 75.0% |
| **VGG16, manual class weights** | **86.7%** (macro F1 0.82) |

¹ Figure from the project report; the saved notebook does not contain this run's output.

For reference, always predicting `spheroidite` would score 62.5% (75 of 120).

### Best model, per class

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| network | 1.00 | 0.90 | 0.95 | 20 |
| pearlite | 0.67 | 0.67 | 0.67 | 3 |
| pearlite+spheroidite | 0.71 | 0.83 | 0.77 | 6 |
| pearlite+widmanstatten | 1.00 | 1.00 | 1.00 | 1 |
| spheroidite | 0.88 | 0.92 | 0.90 | 75 |
| spheroidite+widmanstatten | 0.69 | 0.60 | 0.64 | 15 |

Best model: VGG16 (ImageNet weights) with a custom head, 224×224 input. The head is trained for 10 epochs, then layers from index 11 are fine-tuned for up to 40 more.

## Limitations

- There is no separate test set. The validation set also guided training and class-weight choices, so the scores are likely optimistic.
- The split is random by image. Related images from the same sample may appear on both sides.
- Three classes have 6 or fewer validation images, so their scores are not reliable.
- **The web app does not run the VGG16 model above.** `app.py` loads `my_model.keras`, expects 128×128 input and predicts 4 categories (Martensite or Bainite, Pearlite, Similar, Spheroidized Cementite). The results in this README do not describe the demo's accuracy.
- The app's property and composition text is general reference information, not measured from the uploaded image.

## Repository structure

```
├── app.py                 # Streamlit app
├── notebooks/
│   └── FINAL_YEAR_P.ipynb # Training experiments
├── requirements.txt
└── README.md
```

## Running the app

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
```

Place `my_model.keras` in the root folder first.

## Reproducing the training

The notebook was written for Google Colab with a GPU. Put the dataset zip in the working directory as `archive.zip`, containing `new_metadata.xlsx` and `For Training/Cropped/`, then run the model sections you need.

## Reference

DeCost, B. L., Hecht, M. D., Francis, T., Webler, B. A., Picard, Y. N., & Holm, E. A. (2017). UHCSDB: UltraHigh Carbon Steel Micrograph DataBase. *Integrating Materials and Manufacturing Innovation*, 6, 197–205.
