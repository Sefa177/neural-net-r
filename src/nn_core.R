# Vectorized Multi-Layer Perceptron (MLP) Engine in Pure R

source("src/activations.R")

nn_create <- function(input_dim, hidden_dim, output_dim, lr = 0.1, seed = 42) {
  set.seed(seed)
  list(
    W1 = matrix(rnorm(input_dim * hidden_dim, sd = sqrt(2 / input_dim)), nrow = input_dim, ncol = hidden_dim),
    b1 = matrix(0, nrow = 1, ncol = hidden_dim),
    W2 = matrix(rnorm(hidden_dim * output_dim, sd = sqrt(2 / hidden_dim)), nrow = hidden_dim, ncol = output_dim),
    b2 = matrix(0, nrow = 1, ncol = output_dim),
    lr = lr
  )
}

nn_forward <- function(net, X) {
  Z1 <- sweep(X %*% net$W1, 2, net$b1, "+")
  A1 <- tanh_act(Z1)
  Z2 <- sweep(A1 %*% net$W2, 2, net$b2, "+")
  A2 <- sigmoid(Z2)
  list(Z1 = Z1, A1 = A1, Z2 = Z2, A2 = A2)
}

nn_step <- function(net, X, Y) {
  m <- nrow(X)
  cache <- nn_forward(net, X)

  # Output layer gradients
  dZ2 <- (cache$A2 - Y) * sigmoid_deriv(cache$A2)
  dW2 <- (t(cache$A1) %*% dZ2) / m
  db2 <- matrix(colMeans(dZ2), nrow = 1)

  # Hidden layer gradients
  dA1 <- dZ2 %*% t(net$W2)
  dZ1 <- dA1 * tanh_deriv(cache$A1)
  dW1 <- (t(X) %*% dZ1) / m
  db1 <- matrix(colMeans(dZ1), nrow = 1)

  # Gradient descent update
  net$W2 <- net$W2 - net$lr * dW2
  net$b2 <- net$b2 - net$lr * db2
  net$W1 <- net$W1 - net$lr * dW1
  net$b1 <- net$b1 - net$lr * db1

  net
}

nn_train <- function(net, X, Y, epochs = 5000, log_every = 1000) {
  for (ep in seq_len(epochs)) {
    net <- nn_step(net, X, Y)
    if (log_every > 0 && ep %% log_every == 0) {
      pred <- nn_forward(net, X)$A2
      loss <- mse_loss(Y, pred)
      cat(sprintf("[Epoch %5d / %d] MSE Loss: %.6f\n", ep, epochs, loss))
    }
  }
  net
}

nn_predict <- function(net, X) {
  nn_forward(net, X)$A2
}
