# =============================================================================
# BLOCO 6 (VERSÃO FINAL E CORRETA): VALIDAÇÃO DO BASELINE (ESN)
# =============================================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import collections
from sklearn.linear_model import Ridge
import os

# --- FIXAR SEMENTES ALEATÓRIAS PARA REPRODUTIBILIDADE ---
np.random.seed(42)


# --- Funções Globais do Sistema e Controle Robusto ---
def uncertain_param_delta(t):
    return 0.7 + 0.2 * np.sin(0.5 * t)


def disturbance_d(t):
    return 0.25 * (np.sin(t) + np.sin(0.75 * t))


def calculate_K(x):
    x1 = x[0];
    K1 = 2.39 * x1 ** 2 + 0.000461 * x1 - 104.0
    K2 = 5.49 * x1 ** 2 + 0.000936 * x1 - 195.0
    K3 = 2.53 * x1 ** 2 + 3.3e-5 * x1 - 105.0
    return np.array([K1, K2, K3])


def robust_controller_u1(x):
    return calculate_K(x) @ x


# 1. GERAÇÃO OU CARREGAMENTO DOS DADOS CANÔNICOS
DATA_FILENAME = 'training_data.npz'
FS_DATA = 100

if not os.path.exists(DATA_FILENAME):
    print("--- Gerando e salvando o conjunto de dados canônico ---")
    DATA_DURATION = 60
    t_data = np.arange(0, DATA_DURATION, 1 / FS_DATA)
    x0_gen = [0.0, 0.0, 0.0]


    def generate_filtered_noise(t_points, fs, cutoff_freq, u_limit=6.0):
        white_noise = np.random.randn(len(t_points))
        b, a = signal.butter(2, cutoff_freq, fs=fs, btype='low')
        filtered_noise = signal.lfilter(b, a, white_noise)
        scaled_noise = filtered_noise * (u_limit / 3)
        clipped_noise = np.clip(scaled_noise, -u_limit, u_limit)
        return interp1d(t_points, clipped_noise, bounds_error=False, fill_value=0.0)


    u2_func_interpolated_global = generate_filtered_noise(t_data, FS_DATA, 1.0)


    def van_der_pol_system_datagen(t, x):
        u2 = u2_func_interpolated_global(t)
        u1 = robust_controller_u1(x);
        u = u1 + u2
        d = disturbance_d(t);
        delta = uncertain_param_delta(t)
        x1, x2, x3 = x;
        dx1dt = x2;
        dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u + d;
        dx3dt = x1
        return [dx1dt, dx2dt, dx3dt]


    solution_data = solve_ivp(van_der_pol_system_datagen, [0, DATA_DURATION], x0_gen, t_eval=t_data)

    y_data = solution_data.y[0, :]
    u1_data = np.array([robust_controller_u1(x) for x in solution_data.y.T])
    u2_data = u2_func_interpolated_global(t_data)

    np.savez(DATA_FILENAME, y_data=y_data, u1_data=u1_data, u2_data=u2_data)
    print(f"Dados salvos em '{DATA_FILENAME}'.")
else:
    print(f"--- Carregando dados de '{DATA_FILENAME}' ---")
    data = np.load(DATA_FILENAME)
    y_data, u1_data, u2_data = data['y_data'], data['u1_data'], data['u2_data']

# 2. TREINAMENTO DO MODELO ESN (COM FORMATO E HIPERPARÂMETROS CORRETOS)
print("\n--- Treinando o modelo ESN (Baseline) ---")
m = 5;
tau = 7


# <<< CORREÇÃO CRÍTICA AQUI: Formato do vetor de entrada como no artigo >>>
def create_time_series_dataset_final(y, u1, u2, m, tau):
    X, y_target = [], []
    # O histórico de u2 precisa ir até k-(m-1)τ-τ = k-mτ
    start_index = m * tau

    for i in range(start_index, len(y)):
        y_hist = [y[i - k * tau] for k in range(1, m)]  # Y[k-τ]
        u1_hist = [u1[i - k * tau] for k in range(1, m)]  # U₁[k-τ]
        # U₂[k-2τ] - Histórico de u2 começa com um atraso maior
        u2_hist = [u2[i - k * tau] for k in range(2, m + 1)]

        # O vetor é: y[k], m-1 de y_hist, m-1 de u1_hist, m-1 de u2_hist
        feature_vector = [y[i]] + y_hist + u1_hist + u2_hist

        X.append(feature_vector)
        y_target.append(u2[i])
    return np.array(X), np.array(y_target)


X_train, y_train = create_time_series_dataset_final(y_data, u1_data, u2_data, m, tau)


class ESN_Final:
    def __init__(self, n_inputs, n_reservoir, spectral_radius, leak_rate, alpha=1e-4):
        self.n_inputs = n_inputs;
        self.n_reservoir = n_reservoir;
        self.spectral_radius = spectral_radius
        self.leak_rate = leak_rate;
        self.alpha = alpha
        self.W_in = (np.random.rand(n_reservoir, n_inputs) - 0.5) * 2
        W_sparse = np.random.rand(n_reservoir, n_reservoir) - 0.5
        self.W = W_sparse * (spectral_radius / np.max(np.abs(np.linalg.eigvals(W_sparse))))
        self.state = np.zeros((n_reservoir, 1))
        self.regressor = None

    def fit(self, X, y, washout_period=100):
        states = np.zeros((len(X), self.n_reservoir))
        for i in range(len(X)):
            u = X[i].reshape(-1, 1)
            self.state = (1 - self.leak_rate) * self.state + self.leak_rate * np.tanh(
                self.W @ self.state + self.W_in @ u)
            states[i, :] = self.state.flatten()

        self.regressor = Ridge(alpha=self.alpha).fit(states[washout_period:], y[washout_period:])
        return self

    def predict_step(self, x_input):
        u = x_input.reshape(-1, 1)
        self.state = (1 - self.leak_rate) * self.state + self.leak_rate * np.tanh(self.W @ self.state + self.W_in @ u)
        return self.regressor.predict(self.state.T)[0]

    def reset_state(self):
        self.state = np.zeros((self.n_reservoir, 1))


# <<< CORREÇÃO CRÍTICA AQUI: Usando os hiperparâmetros do artigo >>>
esn = ESN_Final(n_inputs=X_train.shape[1],
                n_reservoir=1245,
                spectral_radius=0.356,
                leak_rate=0.577)
esn.fit(X_train, y_train)
print("Treinamento do ESN concluído.")

# 3. SIMULAÇÃO EM MALHA FECHADA (COM VETOR DE ENTRADA CORRETO)
print("\n--- Simulando o sistema com controle ESN (Corrigido) ---")
esn.reset_state()


class MLController_Final:
    def __init__(self, model, m, tau, fs, u_limit=6.0):
        self.model = model;
        self.m = m;
        self.tau = tau;
        self.fs = fs;
        self.u_limit = u_limit
        self.hist_len = m * tau + 1
        self.y_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.u1_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.u2_hist = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.last_time = -1.0;
        self.dt = 1 / fs

    def get_control(self, t, y_current, u1_current):
        if t - self.last_time < self.dt and self.last_time != -1.0: return self.u2_hist[-1]

        self.last_time = t;
        self.y_hist.append(y_current);
        self.u1_hist.append(u1_current)

        # Constrói o vetor de características EXATAMENTE como no treinamento
        y_hist = [self.y_hist[-1 - k * self.tau] for k in range(1, self.m)]
        u1_hist = [self.u1_hist[-1 - k * self.tau] for k in range(1, self.m)]
        u2_hist = [self.u2_hist[-1 - k * self.tau] for k in range(2, self.m + 1)]
        feature_vector = np.array([y_current] + y_hist + u1_hist + u2_hist)

        u2_predicted = self.model.predict_step(feature_vector)

        nu = self.u_limit;
        u2_final = 0.5 * np.sqrt(2) * nu * np.tanh(u2_predicted / nu)
        self.u2_hist.append(u2_final)
        return u2_final


ml_controller_instance = MLController_Final(esn, m, tau, FS_DATA)


def closed_loop_system_dynamics(t, x):
    y_current = x[0];
    u1 = robust_controller_u1(x)
    u2 = ml_controller_instance.get_control(t, y_current, u1)
    u = u1 + u2;
    d = disturbance_d(t);
    delta = uncertain_param_delta(t)
    x1, x2, x3 = x;
    dx1dt = x2;
    dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u + d;
    dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]


def baseline_system_dynamics(t, x):
    u1 = robust_controller_u1(x);
    d = disturbance_d(t);
    delta = uncertain_param_delta(t)
    x1, x2, x3 = x;
    dx1dt = x2;
    dx2dt = -x1 + delta * (1 - x1 ** 2) * x2 + u1 + d;
    dx3dt = x1
    return [dx1dt, dx2dt, dx3dt]


SIM_DURATION = 40
x0 = [0.0, 0.0, 0.0]
t_eval = np.arange(0, SIM_DURATION, 1 / FS_DATA)

solution_baseline = solve_ivp(baseline_system_dynamics, [0, SIM_DURATION], x0, t_eval=t_eval)
y_baseline = solution_baseline.y[0]

solution_esn = solve_ivp(closed_loop_system_dynamics, [0, SIM_DURATION], x0, t_eval=t_eval)
y_esn_controlled = solution_esn.y[0]

norm_y_baseline = np.linalg.norm(y_baseline)
norm_y_esn = np.linalg.norm(y_esn_controlled)
performance_gain = (1 - (norm_y_esn / norm_y_baseline)) * 100

print("\n--- Resultados de Controle (ESN Baseline Final e Corrigido) ---")
print(f"Norma L2 da saída (Apenas Robusto): {norm_y_baseline:.4f}")
print(f"Norma L2 da saída (Robusto + ESN): {norm_y_esn:.4f}")
print(f"Ganho de Performance J(y) [ESN]: {performance_gain:.2f}%")

plt.figure(figsize=(12, 7))
plt.plot(t_eval, y_baseline * 100, 'b--', label='Apenas Controle Robusto (y₀)')
plt.plot(t_eval, y_esn_controlled * 100, 'r-', label='Controle Robusto + ESN (y)')
plt.title('Desempenho do Controlador Baseline (ESN) - Resultado Final')
plt.xlabel('t (s)');
plt.ylabel('y(t) [x 10⁻²]');
plt.grid(True);
plt.legend()
plt.ylim(-2.5, 2.5);
plt.show()