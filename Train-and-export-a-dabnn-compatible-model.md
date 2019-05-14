The converter `onnx2bnn` now simply marks convolutions whose weights are binary (+1/-1) as binary convolutions. 

However, since binary convolutions are not supported natively by training frameworks (e.g., TensorFlow Lite, PyTorch, MXNet), so there are various custom implementations of binary convolutions.

There are some notable things when implementing a correct and dabnn-compatible binary convolution operation:

1. The input of binary convolutions should only be +1/-1, but the padding value of convolution is 0.

2. PyTorch doesn't support export ONNX sign operator (until [my PR](https://github.com/pytorch/pytorch/pull/20470) gets merged)

So we provide a "standard" PyTorch implementation here. The implementations TensorFlow, MXNet and other training frameworks should be similar. https://gist.github.com/daquexian/7db1e7f1e0a92ab13ac1ad028233a9eb