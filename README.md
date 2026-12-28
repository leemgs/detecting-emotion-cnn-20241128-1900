<p align="center">
  <img src="assets/repo-logo.svg" alt="detecting-emotion-cnn-20241128-1900 logo" width="100%">
</p>

[![View Real-Time Emotion Recognition from USB Camera with Deep CNNs on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://kr.mathworks.com/matlabcentral/fileexchange/176528-real-time-emotion-recognition-from-usb-camera-with-deep-cnns)

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE.md) 
![Gitter](https://img.shields.io/gitter/room/leemgs/detecting-emotion-cnn-20241128-1900) ![GitHub repo size](https://img.shields.io/github/repo-size/leemgs/detecting-emotion-cnn-20241128-1900) ![GitHub issues](https://img.shields.io/github/issues/leemgs/detecting-emotion-cnn-20241128-1900) ![GitHub pull requests](https://img.shields.io/github/issues-pr/leemgs/detecting-emotion-cnn-20241128-1900) ![GitHub contributors](https://img.shields.io/github/contributors/leemgs/detecting-emotion-cnn-20241128-1900)


# Real-Time Emotion Recognition from USB Camera with Deep CNNs

This repository contains a MATLAB Live Script that builds, trains and validates a
Convolutional Neural Network (CNN) for facial emotion recognition on the CK+
dataset (48x48 grayscale faces, 7 classes) and then classifies frames from a live
USB/IP camera in real time. A set of Python helpers emulates a USB camera on Linux
(`v4l2loopback` + `pyfakewebcam`) so the live part can be developed without a
physical webcam.

---

### Table of Contents
1. [Introduction](#introduction)
2. [Repository Structure](#repository-structure)
3. [Requirements](#requirements)
4. [Steps to Run](#steps-to-run)
5. [Key Sections](#key-sections)
6. [USB Camera Integration](#usb-camera-integration)
7. [Output](#output)
8. [License](#license)
9. [Acknowledgments](#acknowledgments)

---

### Introduction

This project leverages the CK+ dataset and a CNN model implemented in MATLAB to classify emotions into one of seven categories
(anger, contempt, disgust, fear, happy, sadness, surprise). The final model is capable of processing real-time images from a live camera feed to detect emotions.

## Screenshot 1: screenshot01.png
<img src="screenshot01.png" alt="Screenshot 01" width="840" height="480">

## Screenshot 2: screenshot02.png
<img src="screenshot02.png" alt="Screenshot 02" width="840" height="480">

---

### Repository Structure

```
real-time-emotion-recognition.mlx   # MATLAB Live Script (R2024b): dataset → CNN → training → validation → live camera
datasets/CK+48/<emotion>/           # CK+48 images (981 files in 7 class folders); datasets/README.md lists other datasets
fake-usb-camera/                    # Fake USB camera (v4l2loopback /dev/video20) setup guide and Python feeders
  emotion-red-blue.py               #   alternating red/blue frames (640x480)
  emotion-flashing-face.py          #   alternating face image / black frames (1280x720)
  emotion-combination-two-videos.py #   real webcam (/dev/video0) composited on background.jpg via a BodyPix server
  requirements.txt
model-tuning/README.md              # Deeper 8-conv CNN with dropout/batch-norm (architecture notes)
doc/training-optimization-guide.md  # Suggestions for training options and architecture
my-model-architecture.jpg, plot.png # Architecture flowchart and training plot
```

---

### Requirements

1. MATLAB (the Live Script was saved with R2024b) with the following toolboxes:
   - Deep Learning Toolbox
   - Computer Vision Toolbox
   - MATLAB Support Package for USB Webcams (`webcam`) or for IP Cameras (`ipcam`)
2. CK+ dataset — already included under `datasets/CK+48`; original source:
   - [CK+ Dataset on Kaggle](https://www.kaggle.com/datasets/shawon10/ckplus)
3. (Fake) Webcam or IP Camera for real-time testing.
4. For the fake camera (Ubuntu 22.04 / 24.04): `v4l2loopback-dkms`, `ffmpeg` and Python 3 with
   `pip install -r fake-usb-camera/requirements.txt`.

---

### Steps to Run

1. **Open the Live Script**: open `real-time-emotion-recognition.mlx` in MATLAB with the repository root as the current folder.
2. **Dataset**: the script reads `folderPath = 'datasets/CK+48'`; change it if your copy of CK+48 lives elsewhere.
3. **Train the Model**: run sections 3–7 to build the datastore, split it, define the layers and train the CNN.
4. **Validate the Model**: run section 8 for accuracy, the confusion matrix and a single-image prediction.
5. **Real-Time Detection**: start a (fake) camera, then run section 9. The script calls `webcam(20)` as an example. MATLAB webcam indices are positions in `webcamlist`, not Linux device numbers; select the listed fake camera by name or index (or use `ipcam(...)` for an IP camera).

---

### Key Sections

#### 1. **Dataset Preparation**
- **Script**:
  ```matlab
  folderPath = 'datasets/CK+48';
  imds = imageDatastore(folderPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
  [imdstrain, imdsvalid] = splitEachLabel(imds, 0.8, 'randomize');
  ```

- The dataset is divided into training (80%) and validation (20%) subsets by image. Frames from the same subject can appear in both subsets, so this is not an independent subject-held-out evaluation. The labels describe expression categories and should not be interpreted as reliable measurements of a person’s actual emotional state.

#### 2. **CNN Architecture**

![My network model architecture](my-model-architecture.jpg)

1. The network starts with an input layer of 48x48x1 grayscale images.
2. It goes through 5 convolutional layers with progressively more 3x3 filters
   (8 → 16 → 32 → 64 → 128, `'same'` padding), each followed by batch normalization and ReLU.
3. Max pooling layers (2x2, stride 2) follow the 1st, 2nd, 3rd and 5th convolutional blocks.
4. The final layers are a fully connected layer with 512 units (+ ReLU), a fully connected
   layer with 7 units, a softmax layer and a classification layer for the 7 classes.

- **Script** (abridged):
  ```matlab
  layers = [
      imageInputLayer([48 48 1])
      convolution2dLayer(3, 8, 'Padding', 'same')
      batchNormalizationLayer
      reluLayer
      maxPooling2dLayer(2, 'Stride', 2)
      ...
      fullyConnectedLayer(512)
      reluLayer
      fullyConnectedLayer(7)
      softmaxLayer
      classificationLayer];
  ```
  The script also saves the layer graph as `network_architecture.png`.

#### 3. **Training the Model**
- **Options** (SGDM): initial learning rate 0.01, maximum epochs 10, shuffle every epoch.

- **Script**:
  ```matlab
  options = trainingOptions('sgdm', ...
      'InitialLearnRate', 0.01, ...
      'MaxEpochs', 10, ...
      'Shuffle', 'every-epoch', ...
      'ValidationFrequency', 10, ...
      'Verbose', false, ...
      'Plots', 'training-progress');
  convnet = trainNetwork(imdstrain, layers, options);
  ```

#### 4. **Validation**
- Evaluate the model with accuracy metrics and a confusion matrix:
  ```matlab
  YPred = classify(convnet, imdsvalid);
  YValidation = imdsvalid.Labels;
  accuracy = sum(YPred == YValidation) / numel(YValidation);
  plotconfusion(YValidation, YPred);
  ```

A deeper variant (8 convolutional layers with dropout and batch normalization) and its
reported 99.2% inference accuracy are described in [model-tuning/README.md](model-tuning/README.md).

---

### USB Camera Integration

The trained model is used for real-time emotion detection using a USB webcam (or IP camera).

![camera-capture-flow](fake-usb-camera/camera-capture-flow.jpg)

We use a method that emulates a real USB camera to develop effectively:
pre-prepared image files are written to the fake camera device file, and MATLAB captures frames from it.
This method has been tested and reproduced on Ubuntu 22.04 and Ubuntu 24.04.
Detailed setup steps are in the [fake-usb-camera](fake-usb-camera) folder; in short:

```bash
sudo apt-get install v4l2loopback-dkms ffmpeg
sudo modprobe v4l2loopback devices=1 video_nr=20 card_label="fakecam" exclusive_caps=1
cd fake-usb-camera
pip install -r requirements.txt
python3 emotion-red-blue.py        # or emotion-flashing-face.py
ffplay /dev/video20                # check the fake camera output
```

`emotion-combination-two-videos.py` additionally needs a real webcam at `/dev/video0` and a
BodyPix segmentation service listening on `http://localhost:9000`.

- **USB Webcam Example**:
  ```matlab
  webcamlist  % identify the fake camera by its listed name or index
  camera = webcam('fakecam');
  while true
      im = camera.snapshot;
      picture = rgb2gray(im);
      picture = imresize(picture, [48, 48]);
      label = classify(convnet, picture);
      image(im);
      title(char(label));
      drawnow;
  end
  ```

- **IP Camera Example**:
  ```matlab
  camera = ipcam('http://192.168.10.75:8080/video');
  ```

---

### Output

1. **Accuracy**: Displays the classification accuracy for the validation dataset.
2. **Confusion Matrix**: Provides a visual representation of model performance.
3. **Real-Time Predictions**: Displays live webcam feed with detected emotion as the title.

### DEMO
* Play time: 2m 40secs

![Real-Time Emotion Recognition Demo](real-time-emotion-recognition.gif)

---

### License

BSD 3-Clause License — see [LICENSE.md](LICENSE.md).

---

### Acknowledgments

- CK+ dataset provided by Kaggle.
- [MATLAB 2024B](https://matlab.mathworks.com/) and its toolboxes for facilitating deep learning and computer vision.

  ![matlab-for-ai.jpg](matlab-for-ai.jpg)
---
