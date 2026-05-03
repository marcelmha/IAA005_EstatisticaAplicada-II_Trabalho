###################################################################
# TRABALHO DE IAA005 – Estatística Aplicada II                    #
###################################################################

# Instalando os pacotes necessarios
# install.packages(c("plyr", "readr", "dplyr", "caret", "ggplot2", "repr", "glmnet"))

# Carregar pacotes e dados ---------------------------------------------
library(plyr)
library(readr)
library(dplyr)
library(caret)
library(ggplot2)
library(repr)
library(glmnet)

# Carregar dados
load("trabalhosalarios.RData")
dat <- trabalhosalarios

# Pré-processamento - Converter variáveis categóricas para fatores
categorical_vars <- c('husunion', 'husblck', 'hushisp', 'kidge6',
                      'black', 'hispanic', 'union', 'kidlt6')
dat[categorical_vars] <- lapply(dat[categorical_vars], as.factor)

# Particionar o dataset em 80%
set.seed(302)
index <- sample(1:nrow(dat), 0.8 * nrow(dat))
train <- dat[index, ]
test <- dat[-index, ]

# Padronizar variáveis contínuas
cols_std <- c('husage', 'husearns', 'huseduc', 'hushrs', 
              'age', 'educ', 'earns', 'exper')
pre_proc_val <- preProcess(train[, cols_std], method = c("center", "scale"))
train[, cols_std] <- predict(pre_proc_val, train[, cols_std])
test[, cols_std] <- predict(pre_proc_val, test[, cols_std])

# Preparar matrizes para modelagem - Criar variáveis dummy
predictor_vars <- setdiff(names(train), "lwage")
dummies <- dummyVars(~ ., data = train[, predictor_vars])

train_dummies <- predict(dummies, newdata = train)
test_dummies <- predict(dummies, newdata = test)

x_train <- as.matrix(train_dummies)
y_train <- train$lwage
x_test <- as.matrix(test_dummies)
y_test <- test$lwage

# Funções de avaliação 
eval_results_log <- function(true, predicted, df) {
  SSE <- sum((predicted - true)^2)
  SST <- sum((true - mean(true))^2)
  R_square <- 1 - SSE/SST
  RMSE <- sqrt(SSE/nrow(df))
  
  data.frame(
    RMSE_log = RMSE,
    Rsquare_log = R_square
  )
}

eval_results_original <- function(true_log, predicted_log, df) {
  true <- exp(true_log)
  predicted <- exp(predicted_log)
  
  SSE <- sum((predicted - true)^2)
  SST <- sum((true - mean(true))^2)
  R_square <- 1 - SSE/SST
  RMSE <- sqrt(SSE/nrow(df))
  
  data.frame(
    RMSE_original = RMSE,
    Rsquare_original = R_square
  )
}

# Regressão Ridge
lambdas <- 10^seq(2, -3, by = -.1)
cv_ridge <- cv.glmnet(x_train, y_train, alpha = 0, lambda = lambdas)
best_lambda_ridge <- cv_ridge$lambda.min
ridge_model <- glmnet(x_train, y_train, alpha = 0, lambda = best_lambda_ridge)

# Regressão Lasso
cv_lasso <- cv.glmnet(x_train, y_train, alpha = 1, lambda = lambdas)
best_lambda_lasso <- cv_lasso$lambda.min
lasso_model <- glmnet(x_train, y_train, alpha = 1, lambda = best_lambda_lasso)

# Regressão ElasticNet
train_ctrl <- trainControl(
  method = "repeatedcv",
  number = 10,
  repeats = 5,
  search = "random"
)

elastic_model <- train(
  x = x_train,
  y = y_train,
  method = "glmnet",
  tuneLength = 10,
  trControl = train_ctrl
)

# Avaliação dos modelos
get_metrics <- function(model, x, y, type = "glmnet") {
  if(type == "glmnet") {
    pred_log <- predict(model, s = model$lambda.min, newx = x)
  } else {
    pred_log <- predict(model, newdata = x)
  }
  
  metrics_log <- eval_results_log(y, pred_log, data.frame(x))
  metrics_original <- eval_results_original(y, pred_log, data.frame(x))
  
  data.frame(
    RMSE_log = metrics_log$RMSE_log,
    Rsquare_log = metrics_log$Rsquare_log,
    RMSE_original = metrics_original$RMSE_original,
    Rsquare_original = metrics_original$Rsquare_original
  )
}

results <- data.frame(
  Modelo = c("Ridge", "Lasso", "ElasticNet"),
  RMSE_log = c(
    get_metrics(ridge_model, x_test, y_test)$RMSE_log,
    get_metrics(lasso_model, x_test, y_test)$RMSE_log,
    get_metrics(elastic_model, x_test, y_test, "caret")$RMSE_log
  ),
  Rsquare_log = c(
    get_metrics(ridge_model, x_test, y_test)$Rsquare_log,
    get_metrics(lasso_model, x_test, y_test)$Rsquare_log,
    get_metrics(elastic_model, x_test, y_test, "caret")$Rsquare_log
  ),
  RMSE_original = c(
    get_metrics(ridge_model, x_test, y_test)$RMSE_original,
    get_metrics(lasso_model, x_test, y_test)$RMSE_original,
    get_metrics(elastic_model, x_test, y_test, "caret")$RMSE_original
  ),
  Rsquare_original = c(
    get_metrics(ridge_model, x_test, y_test)$Rsquare_original,
    get_metrics(lasso_model, x_test, y_test)$Rsquare_original,
    get_metrics(elastic_model, x_test, y_test, "caret")$Rsquare_original
  )
)

#Predição para novos valores
new_data_raw <- data.frame(
  husage = 40,        # idade do marido
  husunion = factor(0, levels = c(0,1)), # marido não tem união estavel
  husearns = 600,     # renda do marido
  huseduc = 13,       # educação do marido
  husblck = factor(1, levels = c(0,1)),  # marido é preto
  hushisp = factor(0, levels = c(0,1)),  # marido não hispânico
  hushrs = 40,        # horas trabalho marido
  kidge6 = factor(1, levels = c(0,1)),   # filhos >6 anos
  age = 38,           # idade esposa
  black = factor(0, levels = c(0,1)),    # esposa não preta
  educ = 13,          # educação esposa
  earns = 600,        # renda esposa
  hispanic = factor(1, levels = c(0,1)), # esposa hispânica
  union = factor(0, levels = c(0,1)),    # esposa sem união estavel
  exper = 18,         # experiência esposa
  kidlt6 = factor(1, levels = c(0,1))    # filhos <6 anos
)

# Pré-processamento
new_data_std <- new_data_raw
new_data_std[, cols_std] <- predict(pre_proc_val, new_data_raw[, cols_std])
new_data_dummies <- predict(dummies, newdata = new_data_std)

# Selecionar melhor modelo
best_model <- if(which.min(results$RMSE_log) == 1) {
  list(model = ridge_model, type = "ridge")
} else if(which.min(results$RMSE_log) == 2) {
  list(model = lasso_model, type = "lasso")
} else {
  list(model = elastic_model, type = "elastic")
}

# Fazer predição
if(best_model$type %in% c("ridge", "lasso")) {
  pred_log <- predict(best_model$model, 
                      s = best_model$model$lambda.min, 
                      newx = new_data_dummies)
} else {
  pred_log <- predict(best_model$model, newdata = new_data_dummies)
}

# Converter para escala original
wage_pred <- exp(as.numeric(pred_log))

# Intervalo de confiança
n <- nrow(train)
s <- sd(train$lwage)
dam <- s/sqrt(n)
CI_log <- c(pred_log - qnorm(0.975)*dam, pred_log + qnorm(0.975)*dam)
CI_original <- exp(CI_log)

# Resultados finais
print(results)
cat("\n=== Melhor modelo ===\n")
cat("Modelo selecionado:", results$Modelo[which.min(results$RMSE_log)])
cat("\n\n=== Predição ===\n")
cat("Prédição Salário-hora (US$):", round(wage_pred, 2))
cat("\nIntervalo de confiança 95% (US$):", round(CI_original, 2))