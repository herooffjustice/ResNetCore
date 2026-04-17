# ResNetCore

A from-scratch PyTorch implementation of ResNet-18, trained on CIFAR-10.

I built this to understand the internals of residual networks — specifically how skip connections affect gradient flow during training, and what the early conv filters actually learn. The model hits ~95% test accuracy after 100 epochs.

## What's in here

- `ResNetCore.ipynb` — full training notebook: architecture, training loop, and visualizations
- `outputs/` — training curves, gradient flow plot, and conv filter grid

## Architecture notes

The original ResNet-18 paper uses a 7×7 conv with stride 2 at the start, designed for 224×224 ImageNet images. Since CIFAR-10 is 32×32, that would destroy spatial information immediately. So the first layer here is a 3×3 conv with stride 1, and there's no max-pooling after it. Everything else follows the paper — 4 residual stages with [64, 128, 256, 512] channels, BasicBlocks with 1×1 projection shortcuts when dimensions change, and global average pooling before the classifier.

Total parameters: ~11.2M

## Training setup

- SGD with momentum 0.9, weight decay 5e-4
- Initial LR of 0.1, decayed with CosineAnnealingLR over 100 epochs
- Augmentation: random crop (padding=4), horizontal flip, color jitter
- Batch size 128

## Results

Reached 94.9% test accuracy at epoch 100. Training was done on Apple M2 (MPS backend).

![Training Curves](outputs/training_curves.png)
![Gradient Flow](outputs/gradient_flow.png)
![Conv Filters](outputs/conv_filters.png)

## Run it yourself

```bash
pip install -r requirements.txt
jupyter notebook ResNetCore.ipynb
```

## Reference

He et al., Deep Residual Learning for Image Recognition, CVPR 2016.
