"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    x = np.array(x, dtype=float)
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        ori = x[i]
        x[i] = ori + eps
        r = f(x)
        x[i] = ori - eps
        l = f(x)
        x[i] = ori
        grad[i] = (r - l) / (2 * eps)
    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    err = np.abs(analytic_grad - numeric_grad) / np.maximum(np.maximum(np.abs(analytic_grad), np.abs(numeric_grad)), tol)
    return np.max(err)

# Step 3 - make_dense
import numpy as np

def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W, b = weight_init_fn(in_dim, out_dim)
    params = {'W': W, 'b': b}

    def _forward(x):
      y = x @ params['W'] + params['b']
      cache = x
      return y, cache

    def _backward(dout, cache):
      dW = cache.T @ dout
      dx = dout @ params['W'].T
      db = np.sum(dout, axis=0)
      return dx, {'W': dW, 'b': db}

    return {
      'params': params,
      'forward': _forward,
      'backward': _backward,
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def _forward(x):
      y = np.maximum(0, x)
      cache = x
      return y, cache
    
    def _backward(dout, cache):
      dx = dout * (cache > 0)
      return dx, {}

    return {
      'params': {},
      'forward': _forward,
      'backward': _backward,
    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    s = np.sqrt(6 / in_dim)
    W = np.random.uniform(-s, s, size=(in_dim, out_dim))
    b = np.zeros(out_dim)
    return W, b

# Step 6 - make_loss
from scipy.special import logsumexp
import numpy as np

def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here
    
    def softmax(x, axis=-1):
      x_shifted = x - np.max(x, axis=axis, keepdims=True)
      exp_x = np.exp(x_shifted)
      return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    def _loss_fn(logits, labels):
      n = logits.shape[0]
      loss = np.mean(logsumexp(logits, axis=1) - logits[np.arange(n), labels])
      d_logits = softmax(logits)
      d_logits[np.arange(n), labels] -= 1.0
      d_logits /= n
      return loss, d_logits

    return _loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    
    def _forward(x):
      y = x
      caches = []
      for layer in layers:
        y, cache = layer['forward'](y)
        caches.append(cache)
      return y, caches

    def _backward(dout, caches):
      dx = dout
      grad_list = []
      for layer, cache in reversed(list(zip(layers, caches))):
        dx, grad = layer['backward'](dx, cache)
        grad_list.append(grad)
      return dx, grad_list[::-1]

    seq = {
      'forward': _forward,
      'backward': _backward,
      'params': [layer['params'] for layer in layers],
    }

    return seq

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits, y)
    dx, param_grads = model['backward'](d_logits, caches)
    return loss, param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd', wd=0.0):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    
    def update(p, g):
      if isinstance(p, dict):
        for k in p:
          update(p[k], g[k])
      elif isinstance(p, (tuple, list)):
        for pi, gi in zip(p, g):
          update(pi, gi)
      else:
        p -= ((g + wd * p) * lr if p.ndim > 1 else g * lr)

    def _step(grads):
      return update(params, grads)

    return {
      'step': _step,
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    
    loss, param_grads = forward_backward(model, loss_fn, x_batch, y_batch)
    optimizer['step'](param_grads)
    
    return loss

# Step 11 - train
import numpy as np

def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    n = len(x)
    history = []
    for epoch in range(epochs):
      perm = rng.permutation(n)
      x_shuf, y_shuf = x[perm], y[perm]
      loss = 0
      for curr in range(0, n, batch_size):
        x_batch = x[curr : curr + batch_size]
        y_batch = y[curr : curr + batch_size]
        loss += train_step(model, loss_fn, optimizer, x_batch, y_batch)
      history.append(loss)
    return history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    # TODO: your approach here

    np.random.seed(seed)
    hidden_dim = 32
    dense1 = make_dense(input_dim, hidden_dim, initialize_weights)
    relu = make_activation()
    dense2 = make_dense(hidden_dim, num_classes, initialize_weights)
    
    layers = [
      dense1,
      relu,
      dense2,
    ]
    
    model = make_sequential(layers)
    loss_fn = make_loss()
    optimizer = make_optimizer(model['params'], lr=0.05)

    rng = np.random.default_rng(seed)
    N = 300

    x = rng.standard_normal((N, input_dim))
    r = np.sum(x**2, axis=1)
    thres = np.quantile(r, np.linspace(0, 1, num_classes + 1)[1:-1])
    y = np.digitize(r, thres)

    epochs = 100
    batch_size = 10
    history = train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed)
    
    logits, _ = model['forward'](x)
    accuracy = float(np.mean((np.argmax(logits, axis=1) == y)))

    metrics = {
      'accuracy': accuracy,
      'x': x,
      'y': y,
    }

    return model, metrics

# Step 13 - improve_generalization
import copy

def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline.

    Inputs:
      baseline_model_fn: zero-arg callable -> fresh untrained sequential model
        (dict with 'forward', 'backward', 'params') matching the data dims.
      x_train, y_train: training features (N, D) and int labels (N,).
      x_val, y_val: validation features (N_val, D) and int labels (N_val,).
      seed: int for deterministic training.

    Returns:
      dict with keys:
        'val_accuracy': float accuracy of the improved model on x_val/y_val
        'baseline_val_accuracy': float val accuracy of plain unregularized SGD
        'predictions': np.ndarray shape (N_val,) int preds from improved model
        'model': the trained improved model

    Required behavior:
      val_accuracy > baseline_val_accuracy
      predictions == argmax(model.forward(x_val), axis=1)
      val_accuracy == mean(predictions == y_val)
      predictions are non-constant (not a trivial single-class predictor)
    """
    # TODO: your approach here

    np.random.seed(seed)
    baseline_model = baseline_model_fn()
    loss_fn = make_loss()
    epochs = 300
    batch_size = 10
    sgd = make_optimizer(baseline_model['params'], lr=0.05)
    
    train(baseline_model, loss_fn, sgd, x_train, y_train, epochs, batch_size, seed)

    baseline_logits, _ = baseline_model['forward'](x_val)
    baseline_val_accuracy = np.mean(np.argmax(baseline_logits, axis=1) == y_val)

    ###

    np.random.seed(seed)
    model = baseline_model_fn()
    decay = make_optimizer(model['params'], lr=0.05, wd=1e-2)

    train(model, loss_fn, decay, x_train, y_train, epochs, batch_size, seed)

    logits, _ = model['forward'](x_val)
    val_accuracy = np.mean(np.argmax(logits, axis=1) == y_val)

    return {
      'val_accuracy': float(val_accuracy),
      'baseline_val_accuracy': float(baseline_val_accuracy),
      'predictions': np.argmax(logits, axis=1),
      'model': model,
    }

