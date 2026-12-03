# Distracted driver detection

Train a 10-class ResNet50 on dashboard-camera JPEGs and export the predicted probability of each driving behavior. The model uses the residual blocks defined in `model.py` and trains from randomly initialized weights.

## Setup

Clone the repository and create a Python 3.12 environment.

```sh
git clone https://github.com/bivashk/distracted-driver-detection.git
cd distracted-driver-detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the competition files after accepting the [State Farm competition rules on Kaggle](https://www.kaggle.com/c/state-farm-distracted-driver-detection/data). Extract the archives, including any nested image archives, into this layout:

```text
dataset/
  driver_imgs_list.csv
  imgs/
    train/
      c0/*.jpg
      ...
      c9/*.jpg
    test/*.jpg
```

The training CSV must contain `subject` (driver ID), `classname` (c0 through c9), and `img` (filename).

## Train and evaluate

```sh
python driver.py train --data dataset --epochs 10 --batch-size 32
```

Training reserves every image of the alphabetically first driver for validation. Pass `--held-out p002` to choose a specific driver in the CSV. Each epoch reports validation loss and accuracy on that driver. The checkpoint with the lowest validation loss is saved to `artifacts/driver.keras`. A single split measures performance on one unseen driver. To run leave-one-driver-out cross-validation across all subjects, use `python driver.py cross-validate --data dataset --epochs 10`. Each fold trains a fresh model and writes its checkpoint and held-out metrics to `artifacts/folds/`. Allow storage for one checkpoint per driver.

## Predict

Run the saved model on a directory of JPEGs or pass the path to one JPEG.

```sh
python driver.py predict --input dataset/imgs/test --output artifacts/predictions.csv
```

Training and prediction both decode RGB images and resize them to 64 × 64. The saved model scales pixel values to the range [0, 1]. The CSV contains one row per filename and ten probability columns. The largest probability identifies the predicted class.

| Column | Driving behavior |
| --- | --- |
| c0 | Safe driving |
| c1 | Texting with right hand |
| c2 | Phone call with right hand |
| c3 | Texting with left hand |
| c4 | Phone call with left hand |
| c5 | Operating the radio |
| c6 | Drinking |
| c7 | Reaching behind |
| c8 | Hair or makeup |
| c9 | Talking to a passenger |

## Notebook

For an interactive run, install Jupyter in the same environment and open the notebook from the repository root. Its cells use the same training and prediction functions as the commands above.

```sh
python -m pip install notebook
jupyter notebook distracted_driver_detection.ipynb
```

## Credits

The original notebook was published in [Sarvesh Kumar Sharma’s Machine Learning Projects](https://github.com/shsarv/Machine-Learning-Projects). The architecture follows [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). The original notebook also references the [DeepLearning.AI convolutional networks course](https://www.coursera.org/learn/convolutional-neural-networks).
