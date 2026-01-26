import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# ==============================================================================
# SEÇÃO 1: DEFINIÇÕES DO SISTEMA E DO CONTROLADOR
# ==============================================================================

def uncertain_param_delta(t):
    """Retorna o valor do parâmetro incerto delta no tempo t."""
    return 0.7 + 0.2 * np.sin(0.5 * t)

def disturbance_d(t):
    """Retorna o valor da perturbação d no tempo t."""
    return 0.25 * (np.sin(t) + np.sin(0.75 * t))

def calculate_K(x):
    """Calcula a matriz de ganho K dependente do estado x."""
    x1 = x[0]
    K1 = 2.39 * x1**2 + 0.000461 * x1 - 104.0
    K2 = 5.49 * x1**2 + 0.000936 * x1 - 195.0
    K3 = 2.53 * x1**2 + 3.3e-5 * x1 - 105.0
    return np.array([K1, K2, K3])

def robust_controller_u1(x):
    """Calcula o sinal de controle u1 = K(x) * x."""
    return calculate_K(x) @ x

def van_der_pol_system(t, x, u2_func):
    """Define as EDOs para o sistema de Van der Pol controlado."""
    x1, x2, x3 = x
    delta = uncertain_param_delta(t)
    d = disturbance_d(t)
    u1 = robust_controller_u1(x)
    u2 = u2_func(t)
    u = u1 + u2
    
    dx1dt = x2
    dx2dt = -x1 + delta * (1 - x1**2) * x2 + u + d
    dx3dt = x1
    
    return [dx1dt, dx2dt, dx3dt]

# ==============================================================================
# SEÇÃO 2: FUNÇÕES AUXILIARES PARA GERAÇÃO E ESTRUTURAÇÃO DE DADOS
# ==============================================================================

def generate_filtered_noise(duration, fs, cutoff_freq, u_limit=6.0):
    """Gera um sinal de ruído branco filtrado, limitado e interpolado."""
    num_samples = int(duration * fs)
    t = np.linspace(0, duration, num_samples)
    white_noise = np.random.randn(num_samples)
    b, a = signal.butter(2, cutoff_freq, fs=fs, btype='low')
    filtered_noise = signal.lfilter(b, a, white_noise)
    scaled_noise = filtered_noise * (u_limit / 3)
    clipped_noise = np.clip(scaled_noise, -u_limit, u_limit)
    return interp1d(t, clipped_noise, bounds_error=False, fill_value=0.0)

def create_dataset_from_article_eq32(y_series, u1_series, u2_series, m, tau, nu):
    """Transforma séries temporais em um dataset (X, y_target) fiel à Eq. 32."""
    X, y_target_u_bar = [], []
    const = 0.5 * np.sqrt(2 * nu)
    clip_val = 0.9999
    u2_clipped = np.clip(u2_series, -nu * clip_val, nu * clip_val)
    u_bar_series = nu * np.arctanh(u2_clipped / const)
    start_index = (m + 1) * tau
    
    for k in range(start_index, len(y_series)):
        feature_vector = [y_series[k]]
        feature_vector.extend([y_series[k - i * tau] for i in range(1, m + 1)])
        feature_vector.extend([u1_series[k - i * tau] for i in range(1, m + 1)])
        feature_vector.extend([u2_series[k - i * tau] for i in range(2, m + 2)])
        X.append(feature_vector)
        y_target_u_bar.append(u_bar_series[k - tau])
        
    return np.array(X), np.array(y_target_u_bar)

# ==============================================================================
# SEÇÃO 3: BLOCO PRINCIPAL DE EXECUÇÃO
# ==============================================================================
if __name__ == "__main__":
    # --- 3.1: Configuração dos Parâmetros ---
    print("--- Fase 1: Configuração ---")
    DATA_DURATION = 60  # Duração em segundos
    FS_DATA = 100       # Frequência de amostragem em Hz
    x0 = [0.0, 0.0, 0.0]
    
    # Parâmetros de estruturação (do artigo)
    m = 5
    tau = 7
    nu = 6.0
    
    # Proporções da divisão dos dados
    TRAIN_RATIO = 0.70
    VALIDATION_RATIO = 0.15
    # O restante (15%) será para teste

    # --- 3.2: Geração dos Dados Brutos da Simulação ---
    print("\n--- Fase 2: Gerando Dados Brutos da Simulação ---")
    t_data = np.arange(0, DATA_DURATION, 1/FS_DATA)
    u2_noise_func = generate_filtered_noise(duration=DATA_DURATION, fs=FS_DATA, cutoff_freq=1.0, u_limit=nu)
    
    solution_data = solve_ivp(
        lambda t, x: van_der_pol_system(t, x, u2_noise_func),
        [0, DATA_DURATION],
        x0,
        t_eval=t_data,
        dense_output=True
    )
    
    # Coleta das séries temporais
    x_data = solution_data.y
    y_data = x_data[0, :]
    u1_data = np.array([robust_controller_u1(x) for x in x_data.T])
    u2_data = u2_noise_func(t_data)
    d_data = np.array([disturbance_d(t) for t in t_data])
    print("Geração de dados brutos concluída.")

    # --- 3.3: Gráfico de Diagnóstico dos Dados Gerados ---
    print("\n--- Fase 3: Gerando Gráfico de Diagnóstico ---")
    fig, axs = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Diagnóstico dos Dados Gerados para Treinamento', fontsize=16)
    axs[0].plot(t_data, y_data, label='Saída do Sistema y(t)')
    axs[0].set_ylabel('y(t)'); axs[0].grid(True); axs[0].legend()
    axs[1].plot(t_data, u1_data, label='Controle Robusto u₁(t)', color='orange')
    axs[1].set_ylabel('u₁(t)'); axs[1].grid(True); axs[1].legend()
    axs[2].plot(t_data, u2_data, label='Sinal de Exploração (Ruído) u₂(t)', color='green')
    axs[2].set_ylabel('u₂(t)'); axs[2].grid(True); axs[2].legend()
    axs[3].plot(t_data, d_data, label='Perturbação Externa d(t)', color='red')
    axs[3].set_ylabel('d(t)'); axs[3].grid(True); axs[3].legend(); axs[3].set_xlabel('Tempo (s)')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # --- 3.4: Estruturação e Divisão dos Dados ---
    print("\n--- Fase 4: Estruturando e Dividindo os Dados ---")
    X_full, y_full = create_dataset_from_article_eq32(y_data, u1_data, u2_data, m, tau, nu)
    
    # Índices para a divisão
    n_samples = len(X_full)
    train_end_idx = int(n_samples * TRAIN_RATIO)
    validation_end_idx = train_end_idx + int(n_samples * VALIDATION_RATIO)
    
    # Divisão
    X_train, y_train = X_full[:train_end_idx], y_full[:train_end_idx]
    X_val, y_val = X_full[train_end_idx:validation_end_idx], y_full[train_end_idx:validation_end_idx]
    X_test, y_test = X_full[validation_end_idx:], y_full[validation_end_idx:]
    
    print(f"Total de amostras estruturadas: {n_samples}")
    print(f"Amostras de Treino: {len(X_train)}")
    print(f"Amostras de Validação: {len(X_val)}")
    print(f"Amostras de Teste: {len(X_test)}")

    # --- 3.5: Salvando os Dados em CSV ---
    print("\n--- Fase 5: Salvando Datasets em Arquivos CSV ---")
    
    # Criar cabeçalhos descritivos
    headers = ['y(k)']
    headers.extend([f'y(k-{i*tau})' for i in range(1, m + 1)])
    headers.extend([f'u1(k-{i*tau})' for i in range(1, m + 1)])
    headers.extend([f'u2(k-{i*tau})' for i in range(2, m + 2)])
    
    # Função para salvar
    def save_to_csv(X, y, filename):
        df = pd.DataFrame(X, columns=headers)
        df['TARGET_u_bar(k-tau)'] = y
        df.to_csv(filename, index=False, float_format='%.6f')
        print(f"Arquivo '{filename}' salvo com sucesso.")
        
    save_to_csv(X_train, y_train, 'training_data.csv')
    save_to_csv(X_val, y_val, 'validation_data.csv')
    save_to_csv(X_test, y_test, 'testing_data.csv')

    # --- 3.6: Gráfico de Desempenho do Controlador Robusto ---
    print("\n--- Fase 6: Gerando Gráfico de Desempenho do Controlador Robusto ---")
    
    # Simulação limpa apenas com u₁
    solution_robust = solve_ivp(
        lambda t, x: van_der_pol_system(t, x, u2_func=lambda t: 0.0),
        [0, DATA_DURATION],
        x0,
        t_eval=t_data,
    )
    y_robust_only = solution_robust.y[0, :]
    
    # Cálculo de "ganho" como atenuação da norma L2
    norm_disturbance = np.linalg.norm(d_data)
    norm_output_robust = np.linalg.norm(y_robust_only)
    attenuation_factor = norm_output_robust / norm_disturbance
    
    plt.figure(figsize=(14, 7))
    plt.plot(t_data, d_data, 'r--', label='Perturbação de Entrada d(t)', alpha=0.7)
    plt.plot(t_data, y_robust_only, 'b-', label='Saída do Sistema y(t) com Controle Robusto (u₁)')
    plt.title(f'Desempenho do Controlador Robusto (CR) na Rejeição de Perturbação\n'
              f'Atenuação da Norma L2: {attenuation_factor:.2f} (quanto menor, melhor)', fontsize=14)
    plt.xlabel('Tempo (s)'); plt.ylabel('Amplitude'); plt.grid(True); plt.legend()
    plt.axhline(0, color='black', linewidth=0.5)
    plt.show()

    print("\nProcesso concluído.")
