# Task A:- CNN From Scratch VS CNN by Transfer Learning (MobileNet)

## Scratch Implementation:-

_Dataset:- 12580 images of cats and dogs dataset_

- Uses PyTorch for making 3 convolutional layers.
- Self implementation of MaxPool and AvgPool using `torch.unfold()`.
- Added stuff like Residual Blocks
- Proper evaluation with training history, loss and accuracy tracking.
- Binary classification of cats and dogs.
- Saving trained model weights and training history for future evaluation.

### Updates:- 
- Created all components, including convolutions, linear layer, pooling, batch normalization etc..
- Made the network flexible to architechture changes
- Added Momentum, Batch Normalisation, lr scheduling, dropout
- Saved the model with best validation accuracy
  
## Transfer Learning:-

_Dataset:- 12580 images of cats and dogs dataset_

- Uses pretrained MobileNetV2 architecture with ImageNet weights.
- Freezing of pretrained layers and replacement of the final classification layer for binary classification.
- Dataset divided into 4000 training images and 1000 validation images
- Training and validation loss and accuracy tracking.
- Evaluation using Confusion Matrix, Accuracy, Precision, Recall and F1 Score.
- Saving trained model weights and training history for future evaluation.

## Final Presentation:-

- Made evalutation.py, where using argv the user can check for different graphs and metrics for the required model (custom / mob-net)
- Prediction of individual image samples with probability scores

## Future Goals
- Adding advanced CNN features like augmentation, and trying multi-class classification 

_Note:- I have been unable to upload the dataset due to github folder size restrictions_
