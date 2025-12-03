"""
Controlador PID Robusto
=======================

Implementação de um controlador PID com características de robustez:
- Anti-windup
- Filtro derivativo
- Saturação de saída
- Ajuste adaptativo de ganhos

O PID é o controlador mais utilizado na indústria e, com modificações
apropriadas, pode apresentar excelente desempenho robusto.
"""

import numpy as np
from typing import Optional, Tuple


class RobustPIDController:
    """
    Controlador PID com características robustas.
    
    Implementa:
    - Anti-windup via back-calculation
    - Filtro passa-baixa no termo derivativo
    - Saturação de saída configurável
    - Setpoint weighting
    
    Attributes:
        Kp: Ganho proporcional
        Ki: Ganho integral
        Kd: Ganho derivativo
        setpoint: Referência desejada
    """
    
    def __init__(self, Kp: float = 1.0, Ki: float = 0.1, Kd: float = 0.01,
                 setpoint: float = 0.0, output_limits: Tuple[float, float] = (-np.inf, np.inf),
                 derivative_filter_coef: float = 0.1, anti_windup_coef: float = 1.0,
                 setpoint_weight_b: float = 1.0, setpoint_weight_c: float = 1.0):
        """
        Inicializa o controlador PID robusto.
        
        Args:
            Kp: Ganho proporcional
            Ki: Ganho integral
            Kd: Ganho derivativo
            setpoint: Referência inicial
            output_limits: Limites de saturação (min, max)
            derivative_filter_coef: Coeficiente do filtro derivativo (N)
            anti_windup_coef: Coeficiente de anti-windup (Tt)
            setpoint_weight_b: Peso do setpoint no termo proporcional
            setpoint_weight_c: Peso do setpoint no termo derivativo
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.output_min, self.output_max = output_limits
        self.N = derivative_filter_coef  # Filtro derivativo
        self.Tt = anti_windup_coef       # Tempo de tracking (anti-windup)
        self.b = setpoint_weight_b       # Peso proporcional
        self.c = setpoint_weight_c       # Peso derivativo
        
        # Estado interno
        self._integral = 0.0
        self._derivative = 0.0
        self._last_measurement = None
        self._last_output = 0.0
        self._last_time = None
    
    def reset(self):
        """Reseta o estado interno do controlador."""
        self._integral = 0.0
        self._derivative = 0.0
        self._last_measurement = None
        self._last_output = 0.0
        self._last_time = None
    
    def _saturate(self, value: float) -> float:
        """Aplica saturação ao valor."""
        return np.clip(value, self.output_min, self.output_max)
    
    def compute(self, measurement: float, dt: float) -> float:
        """
        Calcula a ação de controle PID.
        
        Args:
            measurement: Medição atual do processo
            dt: Intervalo de tempo desde a última chamada
            
        Returns:
            Ação de controle
        """
        # Erro
        error = self.setpoint - measurement
        
        # Termo proporcional (com setpoint weighting)
        P = self.Kp * (self.b * self.setpoint - measurement)
        
        # Termo integral
        I = self._integral
        
        # Termo derivativo (com filtro e setpoint weighting)
        if self._last_measurement is not None:
            # Derivada da medição (evita derivative kick)
            d_measurement = (measurement - self._last_measurement) / dt
            
            # Filtro passa-baixa no derivativo
            alpha = dt * self.N / (1 + dt * self.N)
            self._derivative = alpha * (-self.Kd * d_measurement) + (1 - alpha) * self._derivative
        
        D = self._derivative
        
        # Saída não saturada
        output_unsaturated = P + I + D
        
        # Aplica saturação
        output = self._saturate(output_unsaturated)
        
        # Anti-windup via back-calculation
        saturation_error = output - output_unsaturated
        
        # Atualiza integral com anti-windup
        self._integral += dt * (self.Ki * error + saturation_error / self.Tt)
        
        # Atualiza estados
        self._last_measurement = measurement
        self._last_output = output
        
        return output
    
    def tune_ziegler_nichols(self, Ku: float, Tu: float, controller_type: str = "PID"):
        """
        Ajusta os ganhos usando o método de Ziegler-Nichols.
        
        Args:
            Ku: Ganho crítico (ganho no qual o sistema oscila)
            Tu: Período crítico de oscilação
            controller_type: Tipo de controlador ("P", "PI", "PID")
        """
        if controller_type == "P":
            self.Kp = 0.5 * Ku
            self.Ki = 0.0
            self.Kd = 0.0
        elif controller_type == "PI":
            self.Kp = 0.45 * Ku
            self.Ki = self.Kp / (Tu / 1.2)
            self.Kd = 0.0
        elif controller_type == "PID":
            self.Kp = 0.6 * Ku
            self.Ki = self.Kp / (Tu / 2.0)
            self.Kd = self.Kp * (Tu / 8.0)
        
        self.reset()
    
    def tune_cohen_coon(self, K: float, tau: float, theta: float):
        """
        Ajusta os ganhos usando o método de Cohen-Coon.
        
        Adequado para processos com atraso significativo.
        
        Args:
            K: Ganho do processo
            tau: Constante de tempo
            theta: Tempo morto (atraso)
        """
        r = theta / tau  # Razão de controlabilidade
        
        self.Kp = (1.35 / K) * (tau / theta + 0.185)
        self.Ki = self.Kp * (2.5 - 2.0 * r) / (1.0 - 0.39 * r) / tau
        self.Kd = self.Kp * 0.37 * (1.0 - r) / (1.0 - 0.81 * r) * theta
        
        self.reset()
    
    def get_parameters(self) -> dict:
        """Retorna os parâmetros atuais do controlador."""
        return {
            'Kp': self.Kp,
            'Ki': self.Ki,
            'Kd': self.Kd,
            'setpoint': self.setpoint,
            'output_limits': (self.output_min, self.output_max),
            'derivative_filter': self.N,
            'anti_windup': self.Tt
        }


class PIController(RobustPIDController):
    """Controlador PI (caso especial do PID com Kd=0)."""
    
    def __init__(self, Kp: float = 1.0, Ki: float = 0.1, **kwargs):
        super().__init__(Kp=Kp, Ki=Ki, Kd=0.0, **kwargs)


def simulate_first_order_system(controller: RobustPIDController, 
                                 K: float = 1.0, tau: float = 1.0,
                                 dt: float = 0.01, T: float = 20.0,
                                 disturbance_time: float = 10.0,
                                 disturbance_value: float = 0.5) -> Tuple[np.ndarray, ...]:
    """
    Simula um sistema de primeira ordem com controlador PID.
    
    Sistema: G(s) = K / (tau*s + 1)
    
    Args:
        controller: Instância do controlador PID
        K: Ganho do sistema
        tau: Constante de tempo
        dt: Passo de tempo
        T: Tempo total de simulação
        disturbance_time: Tempo de aplicação da perturbação
        disturbance_value: Valor da perturbação
        
    Returns:
        t, y, u, r: Tempo, saída, controle, referência
    """
    n_steps = int(T / dt)
    
    t = np.linspace(0, T, n_steps)
    y = np.zeros(n_steps)  # Saída do processo
    u = np.zeros(n_steps)  # Ação de controle
    r = np.ones(n_steps) * controller.setpoint  # Referência
    
    controller.reset()
    
    for i in range(1, n_steps):
        # Calcula ação de controle
        u[i] = controller.compute(y[i-1], dt)
        
        # Aplica perturbação
        disturbance = disturbance_value if t[i] >= disturbance_time else 0.0
        
        # Simula processo de primeira ordem (discretizado)
        alpha = dt / (tau + dt)
        y[i] = (1 - alpha) * y[i-1] + alpha * K * (u[i] + disturbance)
    
    return t, y, u, r


def example_temperature_control():
    """
    Exemplo: Controle robusto de temperatura.
    
    Simula um sistema térmico com perturbações.
    """
    # Cria controlador PID robusto
    pid = RobustPIDController(
        Kp=2.0,
        Ki=0.5,
        Kd=0.1,
        setpoint=100.0,  # Temperatura desejada: 100°C
        output_limits=(0.0, 100.0),  # Potência de 0 a 100%
        derivative_filter_coef=10.0,
        anti_windup_coef=0.5
    )
    
    print("=" * 60)
    print("Controlador PID Robusto para Controle de Temperatura")
    print("=" * 60)
    print(f"\nParâmetros: {pid.get_parameters()}")
    
    # Simula o sistema
    t, y, u, r = simulate_first_order_system(
        pid, K=2.0, tau=5.0, dt=0.1, T=50.0,
        disturbance_time=25.0, disturbance_value=-5.0
    )
    
    # Métricas de desempenho
    settling_idx = np.where(np.abs(y - r) < 0.02 * r[0])[0]
    settling_time = t[settling_idx[0]] if len(settling_idx) > 0 else np.inf
    
    overshoot = (np.max(y) - r[0]) / r[0] * 100 if np.max(y) > r[0] else 0.0
    
    print(f"\nResultados da simulação:")
    print(f"  Tempo de acomodação (2%): {settling_time:.2f} s")
    print(f"  Overshoot: {overshoot:.2f}%")
    print(f"  Erro final: {np.abs(y[-1] - r[-1]):.4f}")
    
    return pid, t, y, u, r


if __name__ == "__main__":
    example_temperature_control()
