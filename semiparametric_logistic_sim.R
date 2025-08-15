
#--- Simulation setup ----

library(mgcv)       # for penalized splines (GAM)
library(np)         # kernel semiparametric estimation
library(locfit)     # for local polynomial smoothing

set.seed(123)
n <- 500
nrep <- 200
beta_true <- list(c1 = c(1.0, -0.5), c2 = c(0.5, 0.3))

# define true smooth functions
m_fun <- function(V, c){
  if(c==1) return(sin(pi * V[,1]) + V[,2]^2)
  if(c==2) return(cos(pi * V[,2]) + V[,3]^3)
}
K <- 3 # categories

# store results
beta_est <- array(NA, dim = c(nrep, 2, 2)) # rep × class × covar
amse_m <- matrix(NA, nrep, 2)

# grid for evaluating m(V)
Vgrid <- matrix(runif(200*3), ncol=3)

for(r in 1:nrep){
  # simulate covariates
  X <- matrix(runif(n*2), n, 2)
  V <- matrix(runif(n*3), n, 3)
  
  # compute true pi_ic
  eta <- matrix(0, n, K)
  for(c in 1:(K-1)){
    eta[,c] <- X %*% beta_true[[c]] + m_fun(V, c)
  }
  diag_eta <- exp(eta)
  denom <- rowSums(diag_eta) + 1
  pi <- sweep(diag_eta, 1, denom, "/")
  
  # sample Y
  Y <- apply(pi, 1, function(p) sample(1:(K-1), 1, prob = p))
  
  #--- Robinson residual-based (manual)
  beta_hat_robin <- matrix(0, 2, K-1)
  for(c in 1:(K-1)){
    Yc <- as.numeric(Y == c)
    modelY <- npreg(Yc ~ V)
    modelX <- npreg(X ~ V)
    ey <- residuals(modelY)
    ex <- X - fitted(modelX)
    beta_hat_robin[,c] <- solve(crossprod(ex), crossprod(ex, ey))
  }
  beta_est[r,,] <- beta_hat_robin
  
  #--- Penalized spline via mgcv (GAM multinomial logistic)
  gamfit <- gam(list(Y ~ X[,1] + X[,2] + s(V[,1], V[,2], V[,3]),
                     ~ X[,1] + X[,2] + s(V[,1], V[,2], V[,3])),
                family = multinom(K = K-1), method = "REML")
  
  #--- AMSE for m(V) from GAM
  preds <- predict(gamfit, newdata = data.frame(X=0, V=Vgrid), type="terms")
  mse_m <- colMeans((preds - vapply(1:(K-1), function(c) m_fun(Vgrid, c), numeric(nrow(Vgrid))))^2)
  amse_m[r,] <- mse_m
}

#--- Summary statistics ---
beta_bias <- apply(beta_est, c(2,3), function(x) mean(x) - beta_true[[1]]) 
beta_var  <- apply(beta_est, c(2,3), var)
beta_mse  <- beta_bias^2 + beta_var
beta_rmse <- sqrt(beta_mse)
amse_mean <- colMeans(amse_m)

print(beta_rmse)
print(amse_mean)
