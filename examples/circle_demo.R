source("src/nn_core.R")

cat("=== Pure R Neural Network: 2D Circle Boundary Classifier ===\n")

set.seed(7)
N <- 400
X <- matrix(runif(N * 2, min = -1.2, max = 1.2), nrow = N, ncol = 2)
Y <- matrix(ifelse(X[, 1]^2 + X[, 2]^2 < 0.65, 1, 0), nrow = N, ncol = 1)

net <- nn_create(input_dim = 2, hidden_dim = 12, output_dim = 1, lr = 0.4, seed = 7)
net <- nn_train(net, X, Y, epochs = 5000, log_every = 1000)

preds <- nn_predict(net, X)
acc <- mean((preds > 0.5) == (Y == 1)) * 100
cat(sprintf("\nTraining Accuracy: %.2f%%\n\n", acc))

cat("--- Learned ASCII Decision Map (# = Inside Circle, . = Outside) ---\n")
grid_vals <- seq(1.1, -1.1, length.out = 21)
for (y_val in grid_vals) {
  row_chars <- character(41)
  x_vals <- seq(-1.1, 1.1, length.out = 41)
  for (j in seq_along(x_vals)) {
    p <- nn_predict(net, matrix(c(x_vals[j], y_val), nrow = 1))[1, 1]
    row_chars[j] <- ifelse(p > 0.5, "#", ".")
  }
  cat(paste0(row_chars, collapse = ""), "\n")
}
