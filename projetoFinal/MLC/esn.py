import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge  # NOVO: Importar o regressor Ridge
from pyrcn.echo_state_network import ESNRegressor
import joblib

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

# --- Passo 2: Definir Hiperparparâmetros da ESN ---
esn_params = {
    'hidden_layer_size': 1245,
    'input_scaling': 0.812,
    'spectral_radius': 0.356,
    'leak_rate': 0.577,
    'reservoir_connectivity': 0.523,
    'random_state': 42
}

print("\nConfigurando a ESN com os seguintes hiperparâmetros:")
print(esn_params)

# --- Passo 3: Instanciar, Treinar e Avaliar a ESN ---

# NOVO: Instanciar explicitamente o regressor de saída
# Usamos um alpha pequeno para uma leve regularização.
output_regressor = Ridge(alpha=1e-3)

# NOVO: Passar o regressor para o construtor da ESN
esn_model = ESNRegressor(regressor=output_regressor, **esn_params)

print("\nIniciando o treinamento da ESN...")
esn_model.fit(X_train, y_train)
print("Treinamento da ESN concluído.")

print("\nRealizando previsões no conjunto de teste...")
y_pred_esn = esn_model.predict(X_test)
print("Previsões concluídas.")

mse_esn = mean_squared_error(y_test, y_pred_esn)
print(f"\nDesempenho da ESN no conjunto de teste:")
print(f"Erro Quadrático Médio (MSE): {mse_esn:.6f}")

# --- Passo 4: Visualizar os Resultados da Previsão ---
plt.figure(figsize=(15, 7))
plot_range = 300
plt.plot(y_test[:plot_range], label='Valores Reais (y_test)', color='blue', linewidth=2)
plt.plot(y_pred_esn[:plot_range], label='Previsões da ESN (y_pred_esn)', color='orange', linestyle='--')
plt.title(f'Desempenho da ESN no Conjunto de Teste (Primeiros {plot_range} Pontos)')
plt.xlabel('Amostra de Teste')
plt.ylabel('Valor de ū₂')
plt.legend()
plt.grid(True)
plt.show()

# Salvar o modelo treinado
joblib.dump(esn_model, 'esn_model_trained.pkl')
print("\nModelo ESN treinado salvo em 'esn_model_trained.pkl'")