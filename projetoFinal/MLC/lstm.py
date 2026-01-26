import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# --- Passo 1: Carregar os Dados ---
print("Carregando dados do arquivo 'ml_controller_data.npz'...")
try:
    data = np.load('ml_controller_data.npz')
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    print("Dados carregados com sucesso.")
except FileNotFoundError:
    print("Erro: O arquivo 'ml_controller_data.npz' não foi encontrado.")
    print("Por favor, execute o script do Bloco 3 primeiro.")
    exit()

# --- Passo 2: Preparar os Dados para a LSTM ---
# LSTMs esperam uma entrada 3D: (amostras, timesteps, features)
# No nosso caso, cada amostra é um único "timestep" de um vetor de características.
# Então, o formato será (amostras, 1, número_de_características)

n_features = X_train.shape[1]
X_train_lstm = X_train.reshape((X_train.shape[0], 1, n_features))
X_test_lstm = X_test.reshape((X_test.shape[0], 1, n_features))

print("\nFormato dos dados ajustado para a LSTM:")
print(f"X_train_lstm shape: {X_train_lstm.shape}")
print(f"X_test_lstm shape: {X_test_lstm.shape}")

# --- Passo 3: Construir o Modelo LSTM ---
print("\nConstruindo o modelo LSTM...")

# A arquitetura é uma escolha de design. Começaremos com uma simples e eficaz.
# Uma camada LSTM com 50 neurônios é um bom ponto de partida.
model_lstm = Sequential([
    LSTM(50, activation='relu', input_shape=(1, n_features)),
    Dense(1)  # Camada de saída com 1 neurônio para prever o valor de ū₂
])

# Compilar o modelo
# Usamos o otimizador 'adam' e a perda 'mse', pois é um problema de regressão.
model_lstm.compile(optimizer='adam', loss='mean_squared_error')

model_lstm.summary()

# --- Passo 4: Treinar o Modelo LSTM ---
print("\nIniciando o treinamento da LSTM...")

# Usaremos EarlyStopping para parar o treinamento quando o desempenho parar de melhorar,
# evitando overfitting e economizando tempo.
early_stopping = EarlyStopping(
    monitor='val_loss', # Monitora a perda no conjunto de validação
    patience=10,        # Número de épocas sem melhora antes de parar
    restore_best_weights=True # Restaura os pesos do modelo da melhor época
)

# O treinamento pode levar alguns minutos dependendo do seu hardware.
history = model_lstm.fit(
    X_train_lstm,
    y_train,
    epochs=100,
    batch_size=64,
    validation_split=0.2, # Usar 20% dos dados de treino para validação interna
    callbacks=[early_stopping],
    verbose=1
)

print("Treinamento da LSTM concluído.")

# --- Passo 5: Avaliar o Modelo ---
print("\nRealizando previsões no conjunto de teste...")
y_pred_lstm = model_lstm.predict(X_test_lstm)

# A saída do predict é (n_amostras, 1), então achatamos para (n_amostras,)
y_pred_lstm = y_pred_lstm.flatten()

mse_lstm = mean_squared_error(y_test, y_pred_lstm)
print(f"\nDesempenho da LSTM no conjunto de teste:")
print(f"Erro Quadrático Médio (MSE): {mse_lstm:.6f}")

# --- Passo 6: Visualizar e Salvar os Resultados ---
print("\nGerando e salvando o gráfico de desempenho...")

plt.figure(figsize=(15, 7))
plot_range = 300
plt.plot(y_test[:plot_range], label='Valores Reais (y_test)', color='blue', linewidth=2)
plt.plot(y_pred_lstm[:plot_range], label='Previsões da LSTM (y_pred_lstm)', color='red', linestyle='--')
plt.title(f'Desempenho da LSTM no Conjunto de Teste (Primeiros {plot_range} Pontos)')
plt.xlabel('Amostra de Teste')
plt.ylabel('Valor de ū₂')
plt.legend()
plt.grid(True)

# Salvar a figura em um arquivo
output_filename = 'lstm_performance.png'
plt.savefig(output_filename)
print(f"Gráfico salvo com sucesso em '{output_filename}'")

# Salvar o modelo treinado
model_lstm.save('lstm_model_trained.h5')
print("Modelo LSTM treinado salvo em 'lstm_model_trained.h5'")

# --- Comparação Final ---
mse_esn_baseline = 0.001355 # Valor obtido no Bloco 4
print("\n--- COMPARAÇÃO FINAL DE DESEMPENHO (MSE) ---")
print(f"ESN (Baseline): {mse_esn_baseline:.6f}")
print(f"LSTM:           {mse_lstm:.6f}")

if mse_lstm < mse_esn_baseline:
    improvement = (1 - (mse_lstm / mse_esn_baseline)) * 100
    print(f"\nA LSTM superou a ESN com uma melhora de {improvement:.2f}%.")
else:
    print("\nA ESN apresentou um desempenho superior ou igual à LSTM nesta configuração.")