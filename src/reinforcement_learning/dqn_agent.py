"""
Agente DQN (Deep Q-Network)
===========================

Implementação de um agente DQN para controle baseado em aprendizado por reforço.
O DQN foi o algoritmo que revolucionou o RL ao combinar Q-learning com redes neurais profundas.

Referência:
    Mnih, V., et al. (2015). Human-level control through deep reinforcement learning.
"""

import numpy as np
from typing import Tuple, List, Optional
from collections import deque
import random


class ReplayBuffer:
    """
    Buffer de experiências para Experience Replay.
    
    Armazena transições (s, a, r, s', done) para treinamento do DQN.
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Args:
            capacity: Capacidade máxima do buffer
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """Adiciona uma transição ao buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Amostra um batch aleatório de transições.
        
        Returns:
            Batch de (states, actions, rewards, next_states, dones)
        """
        # Amostragem com verificação de tamanho mínimo
        sample_size = min(batch_size, len(self.buffer))
        if sample_size == 0:
            return None
        batch = random.sample(list(self.buffer), sample_size)
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)


class SimpleQNetwork:
    """
    Rede neural simples para aproximação da função Q.
    
    Implementação básica usando apenas NumPy (sem PyTorch/TensorFlow)
    para fins didáticos e portabilidade.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        """
        Args:
            state_dim: Dimensão do espaço de estados
            action_dim: Número de ações possíveis
            hidden_dim: Dimensão das camadas ocultas
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Inicialização He
        self.W1 = np.random.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, action_dim) * np.sqrt(2.0 / hidden_dim)
        self.b3 = np.zeros(action_dim)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """Função de ativação ReLU."""
        return np.maximum(0, x)
    
    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Derivada da ReLU."""
        return (x > 0).astype(float)
    
    def forward(self, state: np.ndarray) -> np.ndarray:
        """
        Forward pass da rede.
        
        Args:
            state: Estado de entrada (batch_size, state_dim) ou (state_dim,)
            
        Returns:
            Q-values para cada ação
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        
        # Camada 1
        self.z1 = state @ self.W1 + self.b1
        self.a1 = self._relu(self.z1)
        
        # Camada 2
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self._relu(self.z2)
        
        # Camada de saída
        self.z3 = self.a2 @ self.W3 + self.b3
        
        return self.z3.squeeze() if self.z3.shape[0] == 1 else self.z3
    
    def backward(self, state: np.ndarray, target: np.ndarray, 
                 learning_rate: float = 0.001) -> float:
        """
        Backward pass e atualização dos pesos.
        
        Args:
            state: Estado de entrada
            target: Q-values alvo
            learning_rate: Taxa de aprendizado
            
        Returns:
            Perda (MSE)
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if target.ndim == 1:
            target = target.reshape(1, -1)
        
        # Forward
        output = self.forward(state)
        if output.ndim == 1:
            output = output.reshape(1, -1)
        
        batch_size = state.shape[0]
        
        # Perda MSE
        loss = np.mean((output - target) ** 2)
        
        # Gradiente da perda
        d_output = 2 * (output - target) / batch_size
        
        # Camada 3
        d_W3 = self.a2.T @ d_output
        d_b3 = np.sum(d_output, axis=0)
        d_a2 = d_output @ self.W3.T
        
        # Camada 2
        d_z2 = d_a2 * self._relu_derivative(self.z2)
        d_W2 = self.a1.T @ d_z2
        d_b2 = np.sum(d_z2, axis=0)
        d_a1 = d_z2 @ self.W2.T
        
        # Camada 1
        d_z1 = d_a1 * self._relu_derivative(self.z1)
        d_W1 = state.T @ d_z1
        d_b1 = np.sum(d_z1, axis=0)
        
        # Atualização dos pesos (SGD)
        self.W3 -= learning_rate * d_W3
        self.b3 -= learning_rate * d_b3
        self.W2 -= learning_rate * d_W2
        self.b2 -= learning_rate * d_b2
        self.W1 -= learning_rate * d_W1
        self.b1 -= learning_rate * d_b1
        
        return loss
    
    def copy_from(self, other: 'SimpleQNetwork'):
        """Copia os pesos de outra rede."""
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()
        self.W3 = other.W3.copy()
        self.b3 = other.b3.copy()


class DQNAgent:
    """
    Agente DQN (Deep Q-Network).
    
    Implementa:
    - Experience Replay
    - Target Network
    - Epsilon-greedy exploration
    
    Attributes:
        state_dim: Dimensão do espaço de estados
        action_dim: Número de ações discretas
        epsilon: Probabilidade de exploração
    """
    
    def __init__(self, state_dim: int, action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_size: int = 10000,
                 batch_size: int = 64,
                 target_update_freq: int = 100,
                 hidden_dim: int = 64):
        """
        Args:
            state_dim: Dimensão do espaço de estados
            action_dim: Número de ações possíveis
            learning_rate: Taxa de aprendizado
            gamma: Fator de desconto
            epsilon_start: Epsilon inicial
            epsilon_end: Epsilon mínimo
            epsilon_decay: Taxa de decaimento do epsilon
            buffer_size: Tamanho do replay buffer
            batch_size: Tamanho do batch de treinamento
            target_update_freq: Frequência de atualização da target network
            hidden_dim: Dimensão das camadas ocultas
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Redes neurais
        self.q_network = SimpleQNetwork(state_dim, action_dim, hidden_dim)
        self.target_network = SimpleQNetwork(state_dim, action_dim, hidden_dim)
        self.target_network.copy_from(self.q_network)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Contadores
        self.train_step = 0
        self.episode_rewards: List[float] = []
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Seleciona uma ação usando política epsilon-greedy.
        
        Args:
            state: Estado atual
            training: Se está em modo de treinamento
            
        Returns:
            Ação selecionada
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        q_values = self.q_network.forward(state)
        return int(np.argmax(q_values))
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """Armazena uma transição no replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step_update(self) -> Optional[float]:
        """
        Realiza um passo de treinamento.
        
        Returns:
            Perda do passo de treinamento (ou None se buffer insuficiente)
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Amostra batch
        batch_result = self.replay_buffer.sample(self.batch_size)
        if batch_result is None:
            return None
        states, actions, rewards, next_states, dones = batch_result
        
        # Calcula Q-targets
        current_q = self.q_network.forward(states)
        next_q = self.target_network.forward(next_states)
        
        # Garante que os arrays sejam 2D
        if current_q.ndim == 1:
            current_q = current_q.reshape(1, -1)
        if next_q.ndim == 1:
            next_q = next_q.reshape(1, -1)
        
        # Q-target = r + gamma * max_a' Q(s', a') * (1 - done)
        max_next_q = np.max(next_q, axis=1)
        q_targets = current_q.copy()
        
        for i in range(len(actions)):
            q_targets[i, actions[i]] = rewards[i] + self.gamma * max_next_q[i] * (1 - dones[i])
        
        # Atualiza Q-network
        loss = self.q_network.backward(states, q_targets, self.learning_rate)
        
        # Atualiza target network periodicamente
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.target_network.copy_from(self.q_network)
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Retorna os Q-values para um estado."""
        return self.q_network.forward(state)
    
    def get_stats(self) -> dict:
        """Retorna estatísticas do agente."""
        return {
            'epsilon': self.epsilon,
            'train_steps': self.train_step,
            'buffer_size': len(self.replay_buffer),
            'avg_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0
        }


class SimpleEnvironment:
    """
    Ambiente simples para demonstração do DQN.
    
    Simula um problema de controle discreto: manter um carrinho
    próximo à posição zero.
    """
    
    def __init__(self):
        self.state_dim = 2  # [posição, velocidade]
        self.action_dim = 3  # [força negativa, nada, força positiva]
        self.dt = 0.05
        self.max_steps = 200
        
        self.state = None
        self.steps = 0
    
    def reset(self) -> np.ndarray:
        """Reseta o ambiente."""
        # Estado inicial aleatório
        self.state = np.array([
            np.random.uniform(-1, 1),  # posição
            np.random.uniform(-0.5, 0.5)  # velocidade
        ])
        self.steps = 0
        return self.state.copy()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Executa um passo no ambiente.
        
        Args:
            action: 0 (força -), 1 (nada), 2 (força +)
            
        Returns:
            next_state, reward, done, info
        """
        force = (action - 1) * 0.5  # -0.5, 0, 0.5
        
        # Dinâmica simples
        pos, vel = self.state
        vel_new = vel + force * self.dt - 0.1 * pos * self.dt  # Com termo de mola
        pos_new = pos + vel * self.dt
        
        # Limita posição
        pos_new = np.clip(pos_new, -2, 2)
        vel_new = np.clip(vel_new, -2, 2)
        
        self.state = np.array([pos_new, vel_new])
        self.steps += 1
        
        # Recompensa: negativa para distância da origem
        reward = -abs(pos_new) - 0.1 * abs(vel_new)
        
        # Termina se fora dos limites
        done = abs(pos_new) >= 2 or self.steps >= self.max_steps
        
        return self.state.copy(), reward, done, {}


def train_dqn_example(episodes: int = 100, verbose: bool = True) -> DQNAgent:
    """
    Exemplo de treinamento do DQN.
    
    Args:
        episodes: Número de episódios de treinamento
        verbose: Se deve imprimir informações
        
    Returns:
        Agente treinado
    """
    env = SimpleEnvironment()
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        batch_size=32,
        hidden_dim=32
    )
    
    if verbose:
        print("=" * 60)
        print("Treinamento DQN - Ambiente de Controle Simples")
        print("=" * 60)
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step_update()
            
            state = next_state
            total_reward += reward
        
        agent.episode_rewards.append(total_reward)
        
        if verbose and (episode + 1) % 10 == 0:
            stats = agent.get_stats()
            print(f"Episódio {episode + 1:3d} | "
                  f"Recompensa: {total_reward:7.2f} | "
                  f"Média(100): {stats['avg_reward']:7.2f} | "
                  f"Epsilon: {stats['epsilon']:.3f}")
    
    if verbose:
        print("\nTreinamento concluído!")
        print(f"Recompensa média final: {np.mean(agent.episode_rewards[-10:]):.2f}")
    
    return agent


if __name__ == "__main__":
    agent = train_dqn_example(episodes=100)
