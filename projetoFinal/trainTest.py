# =============================================================================
# PROJETO COMPLETO - VERSÃO FINAL CORRIGIDA
# =============================================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import collections
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
# FIXAR SEMENTES ALEATÓRIAS PARA REPRODUTIBILIDADE
np.random.seed(42)
tf.random.set_seed(42)


# --- Funções Globais do Sistema e Controle Robusto ---
def uncertain_param_delta(t):
    return 0.7 + 0.2 * np.sin(0.5 * t)


def disturbance_d(t):
    return 0.25 * (np.sin(t) + np.sin(0.75 * t))


def calculate_K(x):
    x1 = x[0]
    K1 = 2.39 * x1 ** 2 + 0.000461 * x1 - 104.0
    K2 = 5.49 * x1 ** 2 + 0.000936 * x1 - 195.0
    K3 = 2.53 * x1 ** 2 + 3.3e-5 * x1 - 105.0
    return np.array([K1, K2, K3])


def robust_controller_u1(x):
    return calculate_K(x) @ x


# =============================================================================
# BLOCO 1 & 2: GERAÇÃO DE DADOS PARA TREINAMENTO
# =============================================================================
print("--- Bloco 1 & 2: Geração de Dados ---")
DATA_DURATION = 50
FS_DATA = 100
x0 = [0.0, 0.0, 0.0]


def generate_filtered_noise(duration, fs, cutoff_freq, u_limit=6.0):
    num_samples = int(duration * fs)
    t = np.linspace(0, duration, num_samples)
    white_noise = np.random.randn(num_samples)
    b, a = signal.butter(2, cutoff_freq, fs=fs, btype='low')
    filtered_noise = signal.lfilter(b, a, white_noise)
    scaled_noise = filtered_noise * (u_limit / 3)
    clipped_noise = np.clip(scaled_noise, -u_limit, u_limit)
    return interp1d(t, clipped_noise, bounds_error=False, fill_value=0.0)


def van_der_pol_system_datagen(t, x):
    u2_func = u2_func_interpolated_global  # Usa a função global para o solver
    x1, x2, x3 = x
    delta = uncertain_param_delta(t)
    d = disturbance_d(t)
    u1 = robust_controller_u1(x)
    u2 = u2_func(t)
    u = u1 + u2
    dx1dt = x2
    dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u + d
    dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]


u2_func_interpolated_global = generate_filtered_noise(duration=DATA_DURATION, fs=FS_DATA, cutoff_freq=1.0)
t_data = np.arange(0, DATA_DURATION, 1 / FS_DATA)

solution_data = solve_ivp(van_der_pol_system_datagen, [0, DATA_DURATION], x0, t_eval=t_data)

x_data = solution_data.y
y_data = x_data[0, :]
u1_data = np.array([robust_controller_u1(x) for x in x_data.T])
u2_data = u2_func_interpolated_global(t_data)
print("Geração de dados concluída.")

# =============================================================================
# BLOCO 3: ESTRUTURAÇÃO DOS DADOS (CORRIGIDO)
# =============================================================================
print("\n--- Bloco 3: Estruturação de Dados ---")
m = 5
tau = 7


def create_time_series_dataset_corrected(y, u1, u2, m, tau, fs):
    X, y_target = [], []
    dt = 1 / fs
    tau_samples = int(tau * dt)  # tau é um atraso em amostras

    start_index = m * tau

    for i in range(start_index, len(y)):
        target_value = u2[i]

        y_hist = [y[i - k * tau] for k in range(1, m + 1)]
        u1_hist = [u1[i - k * tau] for k in range(1, m + 1)]
        u2_hist = [u2[i - k * tau] for k in range(1, m + 1)]

        feature_vector = [y[i]] + y_hist + u1_hist + u2_hist

        X.append(feature_vector)
        y_target.append(target_value)

    return np.array(X), np.array(y_target)


X_full, y_full = create_time_series_dataset_corrected(y_data, u1_data, u2_data, m, tau, FS_DATA)
split_ratio = 0.8
split_index = int(len(X_full) * split_ratio)
X_train, y_train = X_full[:split_index], y_full[:split_index]
X_test, y_test = X_full[split_index:], y_full[split_index:]
print("Estruturação de dados concluída.")

# =============================================================================
# BLOCO 4: TREINAMENTO E AVALIAÇÃO
# =============================================================================
print("\n--- Bloco 4: Treinamento e Avaliação ---")
X_train_lstm = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
X_test_lstm = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

lstm = Sequential([
    Input(shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
    LSTM(128, activation='tanh'),
    Dense(64, activation='relu'),
    Dense(1)
])

lstm.compile(optimizer='adam', loss='mean_squared_error')
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

lstm.fit(X_train_lstm, y_train, epochs=100, batch_size=128,
         validation_split=0.1, callbacks=[early_stopping], verbose=0)

y_pred_lstm = lstm.predict(X_test_lstm).flatten()
mse_lstm = mean_squared_error(y_test, y_pred_lstm)
print(f"LSTM Mean Squared Error (Teste): {mse_lstm:.6f}")

# =============================================================================
# BLOCO 5: SIMULAÇÃO EM MALHA FECHADA (CORREÇÃO DEFINITIVA)
# =============================================================================
print("\n--- Bloco 5: Simulação em Malha Fechada (Estável) ---")


class MLController_Final:
    def __init__(self, model, m, tau, fs, u_limit=6.0, filter_alpha=0.6):
        self.model = model;
        self.m = m;
        self.tau = tau;
        self.fs = fs
        self.u_limit = u_limit;
        self.filter_alpha = filter_alpha

        self.hist_len = m * tau + 1
        self.y_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.u1_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.u2_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)

        self.last_filtered_u2 = 0.0
        self.last_time = -1.0
        self.dt = 1 / fs

    def get_control(self, t, y_current, u1_current):
        if t - self.last_time < self.dt and self.last_time != -1.0:
            return self.last_filtered_u2

        self.last_time = t
        self.y_hist.append(y_current)
        self.u1_hist.append(u1_current)

        y_hist_vec = [self.y_hist[-1 - k * self.tau] for k in range(1, self.m + 1)]
        u1_hist_vec = [self.u1_hist[-1 - k * self.tau] for k in range(1, self.m + 1)]
        u2_hist_vec = [self.u2_hist[-1 - k * self.tau] for k in range(1, self.m + 1)]
        feature_vector = np.array([y_current] + y_hist_vec + u1_hist_vec + u2_hist_vec)

        X_live = feature_vector.reshape(1, 1, self.model.input_shape[2])
        u2_predicted = self.model.predict(X_live, verbose=0)[0, 0]

        # Suaviza a saída do controlador para evitar "chattering"
        u2_filtered = self.filter_alpha * u2_predicted + (1 - self.filter_alpha) * self.last_filtered_u2
        self.last_filtered_u2 = u2_filtered

        nu = self.u_limit
        u2_final = 0.5 * np.sqrt(2) * nu * np.tanh(u2_filtered / nu)

        self.u2_hist.append(u2_final)
        return u2_final


# Criar uma instância do controlador para a simulação
ml_controller_instance = MLController_Final(lstm, m, tau, FS_DATA)


def closed_loop_system_dynamics(t, x):
    """Esta função será chamada pelo solver `solve_ivp`."""
    y_current = x[0]
    u1 = robust_controller_u1(x)
    u2 = ml_controller_instance.get_control(t, y_current, u1)

    u = u1 + u2
    d = disturbance_d(t)
    delta = uncertain_param_delta(t)

    x1, x2, x3 = x
    dx1dt = x2
    dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u + d
    dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]


# Simulação Baseline (Apenas Robusto)
def baseline_system_dynamics(t, x):
    u1 = robust_controller_u1(x);
    u = u1
    d = disturbance_d(t);
    delta = uncertain_param_delta(t)
    x1, x2, x3 = x
    dx1dt = x2;
    dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u + d;
    dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]


SIM_DURATION = 40
t_eval = np.arange(0, SIM_DURATION, 1 / FS_DATA)

print("Simulando sistema baseline...")
solution_baseline = solve_ivp(baseline_system_dynamics, [0, SIM_DURATION], x0, t_eval=t_eval)
y_baseline = solution_baseline.y[0]

print("Simulando sistema com controle ML...")
solution_ml = solve_ivp(closed_loop_system_dynamics, [0, SIM_DURATION], x0, t_eval=t_eval)
y_ml_controlled = solution_ml.y[0]

# --- Resultados Finais de Controle ---
norm_y_baseline = np.linalg.norm(y_baseline)
norm_y_ml = np.linalg.norm(y_ml_controlled)
performance_gain = (1 - (norm_y_ml / norm_y_baseline)) * 100

print("\n--- Resultados Finais de Controle ---")
print(f"Norma L2 da saída (Apenas Robusto): {norm_y_baseline:.4f}")
print(f"Norma L2 da saída (Robusto + LSTM): {norm_y_ml:.4f}")
print(f"Ganho de Performance J(y): {performance_gain:.2f}%")

plt.figure(figsize=(12, 7))
plt.plot(t_eval, y_baseline * 100, 'b--', label='Apenas Controle Robusto (y₀)')
plt.plot(t_eval, y_ml_controlled * 100, 'k-', label='Controle Robusto + LSTM (y)')
plt.title('Comparação de Desempenho do Controle em Malha Fechada (Resultado Final)')
plt.xlabel('t (s)')
plt.ylabel('y(t) [x 10⁻²]')
plt.grid(True)
plt.legend()
plt.ylim(-2.5, 2.5)
plt.show()