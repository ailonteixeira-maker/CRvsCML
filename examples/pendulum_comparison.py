"""
Comparação: Controlador Robusto vs Aprendizado por Reforço
==========================================================

Este exemplo compara o desempenho de um controlador LQR (robusto)
com um agente DQN (aprendizado por reforço) no problema do pêndulo invertido.

O objetivo é demonstrar as diferenças práticas entre as duas abordagens:
- LQR: Requer modelo do sistema, oferece garantias de estabilidade
- DQN: Aprende por interação, não requer modelo explícito
"""

import numpy as np
import sys
import os

# Adiciona o diretório src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from robust_controller.lqr_controller import LQRController
from reinforcement_learning.dqn_agent import DQNAgent


class PendulumEnvironment:
    """
    Ambiente do pêndulo invertido para comparação.
    
    Usado tanto para simulação do LQR quanto para treinamento do RL.
    """
    
    def __init__(self):
        # Parâmetros físicos
        self.m = 0.1    # massa do pêndulo (kg)
        self.M = 1.0    # massa do carrinho (kg)
        self.L = 0.5    # comprimento do pêndulo (m)
        self.g = 9.81   # gravidade (m/s²)
        self.dt = 0.02  # passo de tempo
        
        # Limites
        self.max_pos = 2.4
        self.max_angle = 0.5  # ~28 graus
        self.max_steps = 500
        
        # Estado: [posição, velocidade, ângulo, velocidade_angular]
        self.state_dim = 4
        self.action_dim = 3  # [força -, nada, força +]
        
        self.state = None
        self.steps = 0
        
        # Matrizes do modelo linear (para LQR)
        self.A = np.array([
            [0, 1, 0, 0],
            [0, 0, -self.m * self.g / self.M, 0],
            [0, 0, 0, 1],
            [0, 0, (self.M + self.m) * self.g / (self.M * self.L), 0]
        ])
        
        self.B = np.array([
            [0],
            [1 / self.M],
            [0],
            [-1 / (self.M * self.L)]
        ])
    
    def reset(self, random_init: bool = True) -> np.ndarray:
        """Reseta o ambiente."""
        if random_init:
            self.state = np.array([
                np.random.uniform(-0.05, 0.05),   # posição
                np.random.uniform(-0.05, 0.05),   # velocidade
                np.random.uniform(-0.05, 0.05),   # ângulo
                np.random.uniform(-0.05, 0.05)    # velocidade angular
            ])
        else:
            self.state = np.array([0.0, 0.0, 0.1, 0.0])  # Pequeno desvio angular
        
        self.steps = 0
        return self.state.copy()
    
    def step(self, action) -> tuple:
        """
        Executa um passo da simulação.
        
        Args:
            action: int (0, 1, 2) para RL ou float para LQR
            
        Returns:
            next_state, reward, done, info
        """
        # Converte ação discreta para força contínua
        if isinstance(action, (int, np.integer)):
            force = (action - 1) * 10.0  # -10, 0, +10 N
        else:
            force = float(action)
        
        # Dinâmica não-linear do pêndulo
        pos, vel, angle, ang_vel = self.state
        
        sin_a = np.sin(angle)
        cos_a = np.cos(angle)
        
        # Equações de movimento (aproximadas)
        temp = (force + self.m * self.L * ang_vel**2 * sin_a) / (self.M + self.m)
        ang_acc = (self.g * sin_a - cos_a * temp) / (self.L * (4/3 - self.m * cos_a**2 / (self.M + self.m)))
        acc = temp - self.m * self.L * ang_acc * cos_a / (self.M + self.m)
        
        # Integração de Euler
        vel_new = vel + acc * self.dt
        pos_new = pos + vel * self.dt
        ang_vel_new = ang_vel + ang_acc * self.dt
        angle_new = angle + ang_vel * self.dt
        
        self.state = np.array([pos_new, vel_new, angle_new, ang_vel_new])
        self.steps += 1
        
        # Recompensa: mantém pêndulo vertical e carrinho no centro
        # Inspirado no ambiente CartPole do Gymnasium
        reward = 1.0 if abs(angle_new) < self.max_angle and abs(pos_new) < self.max_pos else 0.0
        
        # Condições de término
        done = (
            abs(pos_new) > self.max_pos or 
            abs(angle_new) > self.max_angle or 
            self.steps >= self.max_steps
        )
        
        info = {
            'position': pos_new,
            'angle': angle_new,
            'force': force
        }
        
        return self.state.copy(), reward, done, info
    
    def get_linear_model(self) -> tuple:
        """Retorna o modelo linear do sistema."""
        return self.A, self.B


def evaluate_lqr_controller(env: PendulumEnvironment, n_episodes: int = 10) -> dict:
    """
    Avalia o controlador LQR no ambiente.
    
    Returns:
        Dicionário com métricas de desempenho
    """
    # Cria controlador LQR
    A, B = env.get_linear_model()
    Q = np.diag([1, 1, 10, 10])  # Penaliza mais erros de ângulo
    R = np.array([[0.01]])
    
    lqr = LQRController(A, B, Q, R)
    
    total_rewards = []
    total_steps = []
    
    for _ in range(n_episodes):
        state = env.reset(random_init=True)
        episode_reward = 0
        done = False
        
        while not done:
            # Ação do LQR (contínua)
            action = lqr.control(state)
            force = float(action[0])
            
            state, reward, done, _ = env.step(force)
            episode_reward += reward
        
        total_rewards.append(episode_reward)
        total_steps.append(env.steps)
    
    return {
        'mean_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'mean_steps': np.mean(total_steps),
        'max_reward': np.max(total_rewards),
        'controller': lqr
    }


def train_and_evaluate_dqn(env: PendulumEnvironment, 
                           train_episodes: int = 200,
                           eval_episodes: int = 10) -> dict:
    """
    Treina e avalia o agente DQN.
    
    Returns:
        Dicionário com métricas de desempenho
    """
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        hidden_dim=64
    )
    
    # Treinamento
    training_rewards = []
    
    for episode in range(train_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step_update()
            
            state = next_state
            episode_reward += reward
        
        training_rewards.append(episode_reward)
    
    # Avaliação (sem exploração)
    eval_rewards = []
    eval_steps = []
    
    for _ in range(eval_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, _ = env.step(action)
            episode_reward += reward
        
        eval_rewards.append(episode_reward)
        eval_steps.append(env.steps)
    
    return {
        'mean_reward': np.mean(eval_rewards),
        'std_reward': np.std(eval_rewards),
        'mean_steps': np.mean(eval_steps),
        'max_reward': np.max(eval_rewards),
        'training_rewards': training_rewards,
        'agent': agent
    }


def run_comparison():
    """
    Executa a comparação completa entre LQR e DQN.
    """
    print("=" * 70)
    print("COMPARAÇÃO: CONTROLADOR ROBUSTO (LQR) vs APRENDIZADO POR REFORÇO (DQN)")
    print("=" * 70)
    print("\nAmbiente: Pêndulo Invertido (Cart-Pole)")
    print("Objetivo: Manter o pêndulo equilibrado verticalmente")
    print("-" * 70)
    
    env = PendulumEnvironment()
    
    # Avalia LQR
    print("\n[1/2] Avaliando Controlador LQR...")
    print("      (Baseado em modelo matemático do sistema)")
    lqr_results = evaluate_lqr_controller(env, n_episodes=20)
    
    print(f"\n      Resultados LQR:")
    print(f"      - Recompensa média: {lqr_results['mean_reward']:.2f} ± {lqr_results['std_reward']:.2f}")
    print(f"      - Passos médios: {lqr_results['mean_steps']:.0f}")
    print(f"      - Sistema estável: {lqr_results['controller'].is_stable()}")
    
    # Treina e avalia DQN
    print("\n[2/2] Treinando Agente DQN...")
    print("      (Aprendizado por interação com o ambiente)")
    dqn_results = train_and_evaluate_dqn(env, train_episodes=200, eval_episodes=20)
    
    print(f"\n      Resultados DQN (após treinamento):")
    print(f"      - Recompensa média: {dqn_results['mean_reward']:.2f} ± {dqn_results['std_reward']:.2f}")
    print(f"      - Passos médios: {dqn_results['mean_steps']:.0f}")
    
    # Comparação final
    print("\n" + "=" * 70)
    print("RESUMO DA COMPARAÇÃO")
    print("=" * 70)
    
    print("\n┌────────────────────┬─────────────────┬─────────────────┐")
    print("│       Métrica      │       LQR       │       DQN       │")
    print("├────────────────────┼─────────────────┼─────────────────┤")
    print(f"│ Recompensa Média   │ {lqr_results['mean_reward']:>13.2f}   │ {dqn_results['mean_reward']:>13.2f}   │")
    print(f"│ Desvio Padrão      │ {lqr_results['std_reward']:>13.2f}   │ {dqn_results['std_reward']:>13.2f}   │")
    print(f"│ Passos Médios      │ {lqr_results['mean_steps']:>13.0f}   │ {dqn_results['mean_steps']:>13.0f}   │")
    print(f"│ Recompensa Máxima  │ {lqr_results['max_reward']:>13.2f}   │ {dqn_results['max_reward']:>13.2f}   │")
    print("└────────────────────┴─────────────────┴─────────────────┘")
    
    print("\n📊 ANÁLISE:")
    print("-" * 70)
    
    if lqr_results['mean_reward'] > dqn_results['mean_reward']:
        diff = lqr_results['mean_reward'] - dqn_results['mean_reward']
        print(f"• O LQR superou o DQN por {diff:.2f} pontos de recompensa média")
        print("• Isso é esperado porque:")
        print("  - LQR tem acesso ao modelo matemático do sistema")
        print("  - LQR foi projetado especificamente para este problema")
        print("  - DQN precisa de mais episódios para convergir")
    else:
        diff = dqn_results['mean_reward'] - lqr_results['mean_reward']
        print(f"• O DQN superou o LQR por {diff:.2f} pontos de recompensa média")
        print("• Isso pode ocorrer porque:")
        print("  - DQN aprende comportamentos não-lineares")
        print("  - O modelo linear do LQR pode não capturar toda a dinâmica")
    
    print("\n📋 QUANDO USAR CADA ABORDAGEM:")
    print("-" * 70)
    print("\n🔧 Use LQR (Controlador Robusto) quando:")
    print("   ✓ O modelo do sistema é conhecido e preciso")
    print("   ✓ Garantias de estabilidade são essenciais")
    print("   ✓ Recursos computacionais são limitados")
    print("   ✓ Certificação/regulamentação é necessária")
    
    print("\n🤖 Use DQN (Aprendizado por Reforço) quando:")
    print("   ✓ O modelo é desconhecido ou muito complexo")
    print("   ✓ O ambiente permite muitas interações de treinamento")
    print("   ✓ Adaptabilidade a mudanças é prioritária")
    print("   ✓ Soluções não convencionais são aceitáveis")
    
    return lqr_results, dqn_results


if __name__ == "__main__":
    lqr_results, dqn_results = run_comparison()
