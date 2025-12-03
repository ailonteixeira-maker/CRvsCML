"""
Controlador LQR (Linear Quadratic Regulator)
==============================================

Implementação de um controlador LQR para sistemas lineares.
O LQR é uma técnica de controle ótimo que minimiza uma função de custo quadrática.

Equação do sistema:
    dx/dt = Ax + Bu
    
Função de custo:
    J = ∫(x'Qx + u'Ru)dt

A solução ótima é:
    u = -Kx, onde K = R⁻¹B'P
    e P é a solução da equação algébrica de Riccati
"""

import numpy as np
from typing import Tuple, Optional


class LQRController:
    """
    Controlador Linear Quadrático Regulador (LQR).
    
    O LQR encontra o ganho ótimo K que minimiza a função de custo quadrática
    para um sistema linear.
    
    Attributes:
        A: Matriz de estado do sistema (n x n)
        B: Matriz de entrada do sistema (n x m)
        Q: Matriz de ponderação dos estados (n x n)
        R: Matriz de ponderação das entradas (m x m)
        K: Ganho ótimo do controlador (m x n)
        P: Solução da equação de Riccati (n x n)
    """
    
    def __init__(self, A: np.ndarray, B: np.ndarray, 
                 Q: Optional[np.ndarray] = None, 
                 R: Optional[np.ndarray] = None):
        """
        Inicializa o controlador LQR.
        
        Args:
            A: Matriz de estado do sistema (n x n)
            B: Matriz de entrada do sistema (n x m)
            Q: Matriz de ponderação dos estados (padrão: identidade)
            R: Matriz de ponderação das entradas (padrão: identidade)
        """
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        
        n = self.A.shape[0]
        m = self.B.shape[1]
        
        # Matrizes de ponderação padrão
        self.Q = np.asarray(Q, dtype=float) if Q is not None else np.eye(n)
        self.R = np.asarray(R, dtype=float) if R is not None else np.eye(m)
        
        # Calcula o ganho ótimo
        self.K, self.P = self._solve_lqr()
    
    def _solve_riccati(self, max_iter: int = 1000, tol: float = 1e-9) -> np.ndarray:
        """
        Resolve a equação algébrica de Riccati pelo método iterativo (tempo discreto).
        
        Para sistemas em tempo discreto:
        P = Q + A'PA - A'PB(R + B'PB)⁻¹B'PA
        
        Returns:
            P: Solução da equação de Riccati
        """
        A, B, Q, R = self.A, self.B, self.Q, self.R
        n = A.shape[0]
        
        # Chute inicial
        P = np.eye(n)
        
        for _ in range(max_iter):
            # Equação de Riccati em tempo discreto
            P_new = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.inv(R + B.T @ P @ B) @ B.T @ P @ A
            
            if np.max(np.abs(P_new - P)) < tol:
                return P_new
            
            P = P_new
        
        return P
    
    def _solve_lqr(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula o ganho ótimo K do controlador LQR.
        
        Returns:
            K: Ganho ótimo (m x n)
            P: Solução da equação de Riccati (n x n)
        """
        P = self._solve_riccati()
        
        # K = (R + B'PB)⁻¹ B'PA
        K = np.linalg.inv(self.R + self.B.T @ P @ self.B) @ self.B.T @ P @ self.A
        
        return K, P
    
    def control(self, state: np.ndarray) -> np.ndarray:
        """
        Calcula a ação de controle para um dado estado.
        
        Args:
            state: Vetor de estado atual (n,)
            
        Returns:
            u: Ação de controle ótima (m,)
        """
        state = np.asarray(state, dtype=float)
        return -self.K @ state
    
    def simulate(self, x0: np.ndarray, dt: float = 0.01, 
                 T: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Simula o sistema em malha fechada.
        
        Args:
            x0: Estado inicial
            dt: Passo de tempo
            T: Tempo total de simulação
            
        Returns:
            t: Vetor de tempo
            x: Trajetória dos estados
            u: Histórico de controle
        """
        n_steps = int(T / dt)
        n_states = len(x0)
        n_inputs = self.B.shape[1]
        
        t = np.linspace(0, T, n_steps)
        x = np.zeros((n_steps, n_states))
        u = np.zeros((n_steps, n_inputs))
        
        x[0] = x0
        
        for i in range(n_steps - 1):
            u[i] = self.control(x[i])
            # Integração de Euler
            x_dot = self.A @ x[i] + self.B @ u[i]
            x[i + 1] = x[i] + dt * x_dot
        
        u[-1] = self.control(x[-1])
        
        return t, x, u
    
    def get_closed_loop_poles(self) -> np.ndarray:
        """
        Retorna os polos do sistema em malha fechada.
        
        Returns:
            Autovalores de (A - BK)
        """
        A_cl = self.A - self.B @ self.K
        return np.linalg.eigvals(A_cl)
    
    def is_stable(self) -> bool:
        """
        Verifica se o sistema em malha fechada é estável.
        
        Returns:
            True se todos os polos têm parte real negativa
        """
        poles = self.get_closed_loop_poles()
        return np.all(np.real(poles) < 0)


def example_pendulum():
    """
    Exemplo: Controle LQR de um pêndulo invertido.
    
    Estado: [posição, velocidade, ângulo, velocidade_angular]
    Entrada: força no carrinho
    """
    # Parâmetros do sistema
    m = 0.1   # massa do pêndulo (kg)
    M = 1.0   # massa do carrinho (kg)
    L = 0.5   # comprimento do pêndulo (m)
    g = 9.81  # aceleração da gravidade (m/s²)
    
    # Linearização em torno do ponto de equilíbrio (pêndulo para cima)
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, -m*g/M, 0],
        [0, 0, 0, 1],
        [0, 0, (M+m)*g/(M*L), 0]
    ])
    
    B = np.array([
        [0],
        [1/M],
        [0],
        [-1/(M*L)]
    ])
    
    # Matrizes de ponderação
    Q = np.diag([1, 1, 10, 10])  # Penaliza mais os erros de ângulo
    R = np.array([[0.1]])        # Custo do controle
    
    # Cria o controlador
    lqr = LQRController(A, B, Q, R)
    
    print("=" * 60)
    print("Controlador LQR para Pêndulo Invertido")
    print("=" * 60)
    print(f"\nGanho K:\n{lqr.K}")
    print(f"\nPolos em malha fechada:\n{lqr.get_closed_loop_poles()}")
    print(f"\nSistema estável: {lqr.is_stable()}")
    
    # Simula com condição inicial
    x0 = np.array([0.0, 0.0, 0.2, 0.0])  # Pequeno desvio angular
    t, x, u = lqr.simulate(x0, dt=0.01, T=5.0)
    
    print(f"\nSimulação concluída:")
    print(f"  Estado final: {x[-1]}")
    print(f"  Ação de controle final: {u[-1]}")
    
    return lqr, t, x, u


if __name__ == "__main__":
    example_pendulum()
