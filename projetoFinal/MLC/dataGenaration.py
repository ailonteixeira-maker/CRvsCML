import numpy as np
from scipy.integrate import solve_ivp
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd # Usaremos a biblioteca pandas para criar o CSV facilmente

# --- Funções do Bloco 1 (reutilizadas) ---
def uncertain_param_delta(t):
    return 0.7 + 0.2 * np.sin(0.5 * t)

def disturbance_d(t):
    return 0.25 * (np.sin(t) + np.sin(0.75 * t))

def calculate_K(x):
    x1 = x[0]
    K1 = 2.39 * x1**2 + 0.000461 * x1 - 104.0
    K2 = 5.49 * x1**2 + 0.000936 * x1 - 195.0
    K3 = 2.53 * x1**2 + 3.3e-5 * x1 - 105.0
    return np.array([K1, K2, K3])

def robust_controller_u1(x):
    return calculate_K(x) @ x

# --- Passo 2: Gerar Sinal de Ruído Filtrado ---
def generate_filtered_noise(duration, fs, cutoff_freq, u_limit=6.0):
    """Gera um sinal de ruído branco filtrado e limitado."""
    num_samples = int(duration * fs)
    t = np.linspace(0, duration, num_samples)

    # Gerar ruído branco (gaussiano)
    white_noise = np.random.randn(num_samples)

    # Projetar um filtro passa-baixas (Butterworth)
    b, a = signal.butter(2, cutoff_freq, fs=fs, btype='low')

    # Aplicar o filtro
    filtered_noise = signal.lfilter(b, a, white_noise)

    # Escalar o ruído para ter um desvio padrão razoável e então limitar
    # Esta etapa é empírica para garantir boa exploração dentro dos limites
    scaled_noise = filtered_noise * (u_limit / 3)
    clipped_noise = np.clip(scaled_noise, -u_limit, u_limit)

    # Criar uma função de interpolação para uso no solver
    return interp1d(t, clipped_noise, bounds_error=False, fill_value=0.0)

# --- Modificação da Dinâmica do Sistema ---
# A função do Bloco 1 já está pronta para receber u2_func
def van_der_pol_system(t, x, u2_func):
    x1, x2, x3 = x
    delta = uncertain_param_delta(t)
    d = disturbance_d(t)
    u1 = robust_controller_u1(x)

    # Agora u2 é fornecido pela função interpolada
    u2 = u2_func(t)

    u = u1 + u2

    dx1dt = x2
    dx2dt = -x1 + delta * (1 - x1**2) * x2 + u + d
    dx3dt = x1

    return [dx1dt, dx2dt, dx3dt]

# --- Passo 3: Configuração e Execução da Simulação de Coleta ---

# Parâmetros para geração de dados
DATA_DURATION = 50  # Duração em segundos para gerar ~5000 amostras
FS_DATA = 100       # Frequência de amostragem em Hz (100 Hz -> dt = 0.01s)
x0 = [0.0, 0.0, 0.0]

# Gerar a função de ruído u2(t)
u2_func_interpolated = generate_filtered_noise(
    duration=DATA_DURATION,
    fs=FS_DATA,
    cutoff_freq=1.0, # Frequência de corte baixa
    u_limit=6.0
)

# Pontos de tempo para amostragem dos dados
t_data = np.arange(0, DATA_DURATION, 1/FS_DATA)

print("Iniciando simulação para geração de dados de treinamento...")
solution_data = solve_ivp(
    lambda t, x: van_der_pol_system(t, x, u2_func_interpolated),
    [0, DATA_DURATION],
    x0,
    t_eval=t_data,
    dense_output=True
)
print("Simulação concluída.")

# --- Passo 4: Coleta e Visualização dos Dados ---

# Extrai os estados e a saída
x_data = solution_data.y
y_data = x_data[0, :]

# Calcula u1 e u2 nos mesmos instantes de tempo
u1_data = np.array([robust_controller_u1(x) for x in x_data.T])
u2_data = u2_func_interpolated(t_data)

print(f"Dados gerados com sucesso! Formatos dos arrays:")
print(f"t_data: {t_data.shape}")
print(f"y_data: {y_data.shape}")
print(f"u1_data: {u1_data.shape}")
print(f"u2_data: {u2_data.shape}")

# Visualizar os dados gerados
fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

axs[0].plot(t_data, y_data, label='Saída y(t)')
axs[0].set_ylabel('y(t)')
axs[0].grid(True)
axs[0].legend()
axs[0].set_title('Dados Gerados para Treinamento de ML')

axs[1].plot(t_data, u1_data, label='Controle Robusto u₁(t)', color='orange')
axs[1].set_ylabel('u₁(t)')
axs[1].grid(True)
axs[1].legend()

axs[2].plot(t_data, u2_data, label='Sinal de Exploração u₂(t)', color='green')
axs[2].set_ylabel('u₂(t)')
axs[2].set_xlabel('t (s)')
axs[2].grid(True)
axs[2].legend()
axs[2].set_ylim(-7, 7) # Adicionar margem para ver os limites

plt.tight_layout()
plt.show()
m = 5
tau = 7
nu = 6.0


# --- Função de Preparação de Dados (Versão Corrigida) ---
def create_dataset_from_article_eq32(y_series, u1_series, u2_series, m, tau, nu):
    X, y_target_u_bar = [], []
    const = 0.5 * np.sqrt(2 * nu)
    clip_val = 0.9999
    u2_clipped = np.clip(u2_series, -nu * clip_val, nu * clip_val)
    u_bar_series = nu * np.arctanh(u2_clipped / const)
    start_index = (m + 1) * tau

    for k in range(start_index, len(y_series)):
        feature_vector = []
        feature_vector.append(y_series[k])
        feature_vector.extend([y_series[k - i * tau] for i in range(1, m + 1)])
        feature_vector.extend([u1_series[k - i * tau] for i in range(1, m + 1)])
        feature_vector.extend([u2_series[k - i * tau] for i in range(2, m + 2)])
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
headers.extend([f'y(k-{i * tau})' for i in range(1, m + 1)])
headers.extend([f'u1(k-{i * tau})' for i in range(1, m + 1)])
headers.extend([f'u2(k-{i * tau})' for i in range(2, m + 2)])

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

