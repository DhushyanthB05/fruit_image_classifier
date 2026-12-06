# Viva Questions and Short Answers

A revision sheet for the fruit image classifier project.

---

**1. What is the aim of this project?**

To classify an image of a fruit into one of three classes - apple, banana or
orange - using a convolutional neural network trained on a small image dataset.

**2. What is a CNN?**

A convolutional neural network is a deep network for grid-like data. It uses
learnable filters that slide over the image, sharing weights across positions.
This exploits local spatial structure and greatly reduces the parameter count
compared with a fully connected network.

**3. Why use a CNN instead of an MLP for images?**

An MLP flattens the image and loses spatial structure. It also needs a huge
number of parameters. A CNN preserves locality, shares weights and learns
hierarchical visual features.

**4. What are the main layers in your model?**

Three convolution blocks, each with `Conv2d -> BatchNorm2d -> ReLU -> MaxPool`,
followed by adaptive average pooling, dropout and a linear classifier.

**5. How many parameters does the model have?**

94,083 trainable parameters.

**6. What does a convolution layer do?**

It slides a small kernel over the input and computes a dot product at each
position, producing a feature map. Multiple filters learn different patterns.

**7. Why use padding?**

Padding preserves the spatial size across the convolution. With a 3 x 3 kernel
and padding 1, the output has the same height and width as the input before
pooling.

**8. What is max pooling?**

It takes the maximum value in each window. It reduces the spatial resolution,
lowers computation and gives slight translation tolerance.

**9. Why use ReLU?**

`ReLU(x) = max(0, x)` is cheap and does not saturate for positive values,
which helps gradients flow in deep networks.

**10. What is batch normalisation?**

It standardises activations using the mini-batch mean and variance, then
applies learnable scale and shift parameters. It stabilises and speeds up
training.

**11. What is dropout?**

During training, dropout randomly zeroes a fraction of activations. This
prevents co-adaptation and reduces overfitting. It is disabled at inference.

**12. Why is the final layer linear?**

It produces one logit per class. Softmax converts the logits into
probabilities, and cross-entropy compares them with the true class.

**13. What is softmax?**

`softmax(z_i) = exp(z_i) / Σ_j exp(z_j)`. It turns arbitrary real-valued logits
into a probability distribution that sums to one.

**14. What is cross-entropy loss?**

`L = -mean(log p_true)`. It penalises the model when the predicted probability
of the correct class is low.

**15. Which optimiser did you use?**

AdamW, an adaptive optimiser with decoupled weight decay. Learning rate 0.001,
weight decay 0.0001.

**16. What is data augmentation and why use it?**

It applies random transformations such as crops, flips, rotations and colour
jitter during training. It creates varied views of the same image, reducing
overfitting and improving invariance.

**17. Why not augment the validation/test sets?**

Augmentation is random and changes the image. Evaluation should be
deterministic and reflect the real input distribution, so only resize,
normalisation and tensor conversion are applied.

**18. How did you split the dataset?**

The training folder was shuffled with seed 42 and split 85/15 into training and
validation. The official test folder (490 images) was held out entirely.

**19. Why is a validation set needed?**

It is used to select the best checkpoint and tune hyper-parameters without
touching the test set. Using the test set for those decisions would leak
information and make the final estimate optimistic.

**20. What is early stopping?**

Stop training when validation performance has not improved for a fixed number
of epochs. Here the patience was 4. It saves time and reduces overfitting.

**21. What is a confusion matrix?**

A table of actual versus predicted classes. Diagonal cells are correct
predictions; off-diagonal cells show specific confusions.

**22. What are precision, recall and F1?**

- Precision = TP / (TP + FP): of the predicted positives, how many are correct?
- Recall = TP / (TP + FN): of the actual positives, how many were found?
- F1 = harmonic mean of precision and recall.

**23. What is macro F1?**

The unweighted average of the per-class F1 scores. Every class contributes
equally, which is useful for imbalanced data.

**24. What results did you get?**

100% validation accuracy, 100% test accuracy and macro F1 = 1.000 on 490 test
images. The confusion matrix is perfectly diagonal.

**25. Why is the result 100%? Is that suspicious?**

The dataset is controlled: one fruit, mostly white background, consistent
lighting. The classes are visually distinct. A small CNN can separate them
easily. It would be wrong to claim the same accuracy on real-world photos.

**26. Why didn't you use torchvision?**

The project only needs a few transforms. Implementing them with PIL and NumPy
keeps the dependency list smaller and makes the preprocessing explicit and easy
to explain. PyTorch itself is still used for the model and training.

**27. What is in the checkpoint?**

The model state dictionary, class names, preprocessing configuration, metrics
and a format version. This lets `predict.py` rebuild the exact model and
transform pipeline.

**28. How did you test the project?**

Twenty-eight `unittest` tests cover transforms, dataset discovery and splits,
model shapes, metrics, checkpoint round-trip, train/evaluate loops and
visualisation generation.

**29. What are the limitations?**

Only three classes, studio backgrounds, a single apple variety, no object
detection, no transfer learning and no web deployment.

**30. How would you improve it?**

Add more classes and real-world photos, use transfer learning, add Grad-CAM,
export to ONNX, build a web demo, and evaluate on an independent test set.
