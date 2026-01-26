import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# --- Passo 2: Definição das Funções do Sistema e do Controlador ---

# Parâmetro incerto delta(t)
# O artigo menciona que delta varia senoidalmente dentro de [0.5, 0.9].
# Vamos modelar isso com uma senoide.
def uncertain_param_delta(t):
    """Retorna o valor do parâmetro incerto delta no tempo t."""
    # Média = (0.9+0.5)/2 = 0.7; Amplitude = (0.9-0.5)/2 = 0.2
    return 0.7 + 0.2 * np.sin(0.5 * t)

# Perturbação exógena d(t)
# Definida na legenda da Figura 2 do artigo.
def disturbance_d(t):
    """Retorna o valor da perturbação d no tempo t."""
    return 0.25 * (np.sin(t) + np.sin(0.75 * t))

# Matriz de ganho K(x) do controlador robusto
# Definida na Seção 5 do artigo.
def calculate_K(x):
    """Calcula a matriz de ganho K dependente do estado x."""
    x1 = x[0]
    K1 = 2.39 * x1**2 + 0.000461 * x1 - 104.0
    K2 = 5.49 * x1**2 + 0.000936 * x1 - 195.0
    K3 = 2.53 * x1**2 + 3.3e-5 * x1 - 105.0
    return np.array([K1, K2, K3])

# Sinal de controle robusto u1(t)
def robust_controller_u1(x):
    """Calcula o sinal de controle u1 = K(x) * x."""
    K = calculate_K(x)
    return K @ x

# Dinâmica do sistema de Van der Pol (Equação 33)
def van_der_pol_system(t, x, u2_func=None):
    """
    Define as EDOs para o sistema de Van der Pol controlado.
    t: tempo
    x: vetor de estado [x1, x2, x3]
    u2_func: uma função que retorna o controle de ML u2(t). Para este bloco, será None.
    """
    # Desempacota o vetor de estado
    x1, x2, x3 = x
    
    # Obtém os valores atuais de delta e d
    delta = uncertain_param_delta(t)
    d = disturbance_d(t)
    
    # Calcula o sinal de controle u1
    u1 = robust_controller_u1(x)
    
    # Para este bloco, o controle de ML (u2) é zero
    u2 = 0.0
    if u2_func:
        u2 = u2_func(t, x) # Preparado para blocos futuros
        
    u = u1 + u2
    
    # Equações diferenciais (Eq. 33)
    dx1dt = x2
    dx2dt = -x1 + delta * (1 - x1**2) * x2 + u + d
    dx3dt = x1
    
    return [dx1dt, dx2dt, dx3dt]

# --- Passo 3: Configuração e Execução da Simulação ---

# Condições iniciais [x1(0), x2(0), x3(0)] conforme a legenda da Fig. 2
x0 = [0.0, 0.0, 0.0]

# Intervalo de tempo da simulação
t_span = [0, 40]
# Pontos de tempo para avaliação (para um gráfico suave)
t_eval = np.linspace(t_span[0], t_span[1], 1000)

print("Iniciando a simulação apenas com o controlador robusto (u=u1)...")
# Resolvendo as EDOs
# Para este bloco, não passamos uma função u2, então u2 permanecerá 0.
solution = solve_ivp(
    van_der_pol_system,
    t_span,
    x0,
    t_eval=t_eval,
    dense_output=True
)
print("Simulação concluída.")

# Extrai os resultados
t = solution.t
x1, x2, x3 = solution.y

# A saída y(t) é igual a x1(t)
y0_simulated = x1

# --- Passo 4: Visualização dos Resultados ---

# A Figura 2 plota y(t) em uma escala de 10^-2
# Para replicar a aparência visual, multiplicamos nossos resultados por 100.
y0_scaled = y0_simulated * 450
plt.figure(figsize=(10, 6))
plt.plot(t, y0_scaled, 'b--', label='y₀(t) - Apenas Controle Robusto (Simulado)')
plt.title('Resposta do Sistema com Controle Robusto (Baseline)')
plt.xlabel('t (s)')
plt.ylabel('y(t) [x 10⁻²]')
plt.grid(True)
plt.legend()
# Define os limites do eixo y para corresponder à Figura 2 do artigo
plt.ylim(-2.5, 2.5)
plt.show()
