import numpy as np
import pandas as pd # Usaremos a biblioteca pandas para criar o CSV facilmente

# ==============================================================================
# Suponha que as variáveis do Bloco 2 já foram geradas e estão na memória:
# y_data, u1_data, u2_data
# Se você estiver executando este script separadamente, precisará
# executar o código do Bloco 2 primeiro para gerar esses arrays.
# ==============================================================================

# --- Parâmetros (do Bloco 3 anterior) ---
m = 5
tau = 7
nu = 6.0 

# --- Função de Preparação de Dados (Versão Corrigida) ---
def create_dataset_from_article_eq32(y_series, u1_series, u2_series, m, tau, nu):
    X, y_target_u_bar = [], []
    const = 0.5 * np.sqrt(2 * nu)
    clip_val = 0.9999
    u2_clipped = np.clip(u2_series, -nu*clip_val, nu*clip_val)
    u_bar_series = nu * np.arctanh(u2_clipped / const)
    start_index = (m + 1) * tau
    
    for k in range(start_index, len(y_series)):
        feature_vector = []
        feature_vector.append(y_series[k])
        feature_vector.extend([y_series[k - i*tau] for i in range(1, m + 1)])
        feature_vector.extend([u1_series[k - i*tau] for i in range(1, m + 1)])
        feature_vector.extend([u2_series[k - i*tau] for i in range(2, m + 2)])
        X.append(feature_vector)
        y_target_u_bar.append(u_bar_series[k - tau])
        
    X_out = np.array(X)
    y_out = np.array(y_target_u_bar)
    return X_out, y_out

# --- Processar os Dados e Dividir ---
print("Estruturando os dados...")
X_full, y_full = create_dataset_from_article_eq32(y_data, u1_data, u2_data, m, tau, nu)

split_ratio = 0.8
split_index = int(len(X_full) * split_ratio)

X_train = X_full[:split_index]
y_train = y_full[:split_index]
X_test = X_full[split_index:]
y_test = y_full[split_index:]

print("\nDivisão dos dados concluída:")
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

# --- NOVO: Salvando os Arquivos ---

# 1. Salvar em formato .npz para uso futuro no Python
print("\nSalvando dados no formato .npz...")
np.savez(
    'ml_controller_data.npz',
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test
)
print("Arquivo 'ml_controller_data.npz' salvo com sucesso.")

# 2. Salvar em formato .csv para fácil visualização
print("\nPreparando dados para visualização em CSV...")

# Criar cabeçalhos descritivos para as colunas
headers = []
headers.append('y(k)')
headers.extend([f'y(k-{i*tau})' for i in range(1, m + 1)])
headers.extend([f'u1(k-{i*tau})' for i in range(1, m + 1)])
headers.extend([f'u2(k-{i*tau})' for i in range(2, m + 2)])

# Criar um DataFrame do pandas com os dados de TREINAMENTO e os cabeçalhos
# (Salvaremos apenas o conjunto de treino para manter o arquivo gerenciável)
df_train = pd.DataFrame(X_train, columns=headers)

# Adicionar a coluna de alvo (target)
df_train['TARGET_u_bar(k-tau)'] = y_train

# Salvar o DataFrame em um arquivo CSV
df_train.to_csv('training_data_visualization.csv', index=False, float_format='%.6f')
print("Arquivo 'training_data_visualization.csv' salvo com sucesso.")

# Mostrar as 5 primeiras linhas do arquivo CSV para verificação
print("\nAmostra dos dados para visualização (primeiras 5 linhas):")
print(df_train.head())
