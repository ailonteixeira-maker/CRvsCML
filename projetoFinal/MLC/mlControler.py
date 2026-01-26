import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import joblib
import tensorflow as tf
import warnings
from collections import deque

# Ignorar avisos futuros do numpy/tensorflow para uma saída mais limpa
warnings.filterwarnings("ignore", category=FutureWarning)

# --- Passo 1: Funções do Sistema ---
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

# --- Passo 2: Carregar os Modelos Treinados ---
print("Carregando modelos de ML treinados...")
try:
    esn_model = joblib.load('esn_model_trained.pkl')
    lstm_model = tf.keras.models.load_model('lstm_model_trained.h5')
    print("Modelos carregados com sucesso.")
except Exception as e:
    print(f"Erro ao carregar os modelos: {e}")
    print("Certifique-se de que o script de treinamento anterior foi executado e salvou os modelos.")
    exit()

# --- Passo 3: Classe do Controlador de ML ---
class MLController:
    def __init__(self, model, model_type, m, tau, nu):
        self.model = model; self.model_type = model_type; self.m = m
        self.tau = tau; self.nu = nu; self.const = 0.5 * np.sqrt(2) * nu
        self.history_len = m * tau + 1
        self.y_history = deque([0.0] * self.history_len, maxlen=self.history_len)
        self.u1_history = deque([0.0] * self.history_len, maxlen=self.history_len)
        self.u2_history = deque([0.0] * self.history_len, maxlen=self.history_len)
        
    def _prepare_features(self):
        k = -1
        y_hist = [self.y_history[k - i*self.tau] for i in range(1, self.m + 1)]
        u1_hist = [self.u1_history[k - i*self.tau] for i in range(1, self.m + 1)]
        u2_hist = [self.u2_history[k - i*self.tau] for i in range(1, self.m + 1)]
        feature_vector = [self.y_history[k]] + y_hist + u1_hist + u2_hist
        return np.array(feature_vector)

    def get_control_signal(self, y_current, u1_current):
        self.y_history.append(y_current); self.u1_history.append(u1_current)
        features = self._prepare_features()
        if self.model_type == 'lstm':
            features = features.reshape((1, 1, features.shape[0]))
            u_bar_pred = self.model.predict(features, verbose=0).flatten()[0]
        else:
            u_bar_pred = self.model.predict(features.reshape(1, -1)).flatten()[0]
        u2_pred = self.const * np.tanh(u_bar_pred / self.nu)
        self.u2_history.append(u2_pred)
        return u2_pred

# --- Passo 4: Função da Dinâmica do Sistema para Simulação Final ---
def van_der_pol_system_final(t, x, ml_controller):
    x1, x2, x3 = x
    delta = uncertain_param_delta(t); d = disturbance_d(t)
    u1 = robust_controller_u1(x)
    u2 = ml_controller.get_control_signal(y_current=x1, u1_current=u1) if ml_controller else 0.0
    u = u1 + u2
    dx1dt = x2; dx2dt = -x1 + delta * (1 - x1**2) * x2 + u + d; dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]

# --- Passo 5: Execução Sequencial das Simulações e Geração de Gráficos ---
x0 = [0.0, 0.0, 0.0]; t_span = [0, 40]
t_eval = np.linspace(t_span[0], t_span[1], 4000)
m = 5; tau = 7; nu = 6.0

# 1. Simulação e Gráfico do Baseline
print("\nExecutando Simulação 1: Apenas Controle Robusto (Baseline)...")
solution_baseline = solve_ivp(lambda t, x: van_der_pol_system_final(t, x, ml_controller=None),
                              t_span, x0, t_eval=t_eval)
y_baseline = solution_baseline.y[0]

plt.figure(figsize=(15, 8))
plt.plot(t_eval, y_baseline * 100, 'b--', label='Baseline (Apenas u₁)')
plt.title('Resultado da Simulação Baseline', fontsize=16)
plt.xlabel('Tempo (s)', fontsize=12)
plt.ylabel('y(t) [x 10⁻²]', fontsize=12)
plt.grid(True); plt.legend(fontsize=12)
plt.axhline(0, color='black', linewidth=0.5); plt.ylim([-2.5, 2.5])
output_filename_1 = 'resultado_1_baseline.png'
plt.savefig(output_filename_1, dpi=300, bbox_inches='tight')
print(f"Gráfico 1 salvo como '{output_filename_1}'")
plt.close() # Fecha a figura para não interferir na próxima

# 2. Simulação e Gráfico da ESN
print("\nExecutando Simulação 2: Controle Robusto + ESN...")
controller_esn = MLController(esn_model, 'esn', m, tau, nu)
solution_esn = solve_ivp(lambda t, x: van_der_pol_system_final(t, x, controller_esn),
                         t_span, x0, t_eval=t_eval)
y_esn = solution_esn.y[0]

def performance_gain(y, y0):
    return (1 - (np.linalg.norm(y) / np.linalg.norm(y0))) * 100

gain_esn = performance_gain(y_esn, y_baseline)
print(f"Ganho de Performance da ESN: {gain_esn:.2f}%")

plt.figure(figsize=(15, 8))
plt.plot(t_eval, y_baseline * 100, 'b--', label='Baseline (Apenas u₁)')
plt.plot(t_eval, y_esn * 100, 'g-', label=f'Controle ESN (Ganho: {gain_esn:.2f}%)', linewidth=2)
plt.title('Comparação de Desempenho: Baseline vs. ESN', fontsize=16)
plt.xlabel('Tempo (s)', fontsize=12)
plt.ylabel('y(t) [x 10⁻²]', fontsize=12)
plt.grid(True); plt.legend(fontsize=12)
plt.axhline(0, color='black', linewidth=0.5); plt.ylim([-2.5, 2.5])
output_filename_2 = 'resultado_2_comparacao_esn.png'
plt.savefig(output_filename_2, dpi=300, bbox_inches='tight')
print(f"Gráfico 2 salvo como '{output_filename_2}'")
plt.close() # Fecha a figura

# 3. Simulação e Gráfico Final com LSTM
print("\nExecutando Simulação 3: Controle Robusto + LSTM...")
controller_lstm = MLController(lstm_model, 'lstm', m, tau, nu)
solution_lstm = solve_ivp(lambda t, x: van_der_pol_system_final(t, x, controller_lstm),
                          t_span, x0, t_eval=t_eval)
y_lstm = solution_lstm.y[0]

gain_lstm = performance_gain(y_lstm, y_baseline)
print(f"Ganho de Performance da LSTM: {gain_lstm:.2f}%")

plt.figure(figsize=(15, 8))
plt.plot(t_eval, y_baseline * 100, 'b--', label='Baseline (Apenas u₁)')
plt.plot(t_eval, y_esn * 100, 'g-', label=f'Controle ESN (Ganho: {gain_esn:.2f}%)', linewidth=2)
plt.plot(t_eval, y_lstm * 100, 'r:', label=f'Controle LSTM (Ganho: {gain_lstm:.2f}%)', linewidth=2.5)
plt.title('Comparação Final de Desempenho dos Controladores', fontsize=16)
plt.xlabel('Tempo (s)', fontsize=12)
plt.ylabel('y(t) [x 10⁻²]', fontsize=12)
plt.grid(True); plt.legend(fontsize=12)
plt.axhline(0, color='black', linewidth=0.5); plt.ylim([-2.5, 2.5])
output_filename_3 = 'resultado_3_comparacao_final.png'
plt.savefig(output_filename_3, dpi=300, bbox_inches='tight')
print(f"Gráfico 3 salvo como '{output_filename_3}'")

print("\n--- Simulações e geração de gráficos concluídas. ---")
plt.show() # Mostra o último gráfico na tela