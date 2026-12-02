source("src/nn_core.R")

cat("=== Pure R Neural Network: Non-Linear XOR Benchmark ===\n")

X <- matrix(c(
  0, 0,
  0, 1,
  1, 0,
  1, 1
), nrow = 4, byrow = TRUE)

Y <- matrix(c(0, 1, 1, 0), nrow = 4)

net <- nn_create(input_dim = 2, hidden_dim = 6, output_dim = 1, lr = 0.5, seed = 101)
net <- nn_train(net, X, Y, epochs = 4000, log_every = 800)

preds <- nn_predict(net, X)
cat("\n--- Final Predictions ---\n")
for (i in seq_len(nrow(X))) {
  cat(sprintf("Input: [%d, %d] -> Target: %d | Predicted: %.4f (Class: %d)\n",
              X[i, 1], X[i, 2], Y[i, 1], preds[i, 1], ifelse(preds[i, 1] > 0.5, 1, 0)))
}
