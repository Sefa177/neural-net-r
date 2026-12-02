# Activation functions and their derivatives for Pure R Neural Network

sigmoid <- function(z) {
  1 / (1 + exp(-pmax(pmin(z, 500), -500)))
}

sigmoid_deriv <- function(a) {
  a * (1 - a)
}

tanh_act <- function(z) {
  tanh(z)
}

tanh_deriv <- function(a) {
  1 - (a ^ 2)
}

mse_loss <- function(y_true, y_pred) {
  mean((y_true - y_pred) ^ 2)
}
