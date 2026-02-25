"""
Agente PPO (Proximal Policy Optimization)
=========================================

Implementação de um agente PPO para controle baseado em aprendizado por reforço.
PPO é um dos algoritmos mais populares de RL devido à sua estabilidade e facilidade de uso.

Referência:
    Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms.
"""

import numpy as np
from typing import Tuple, List, Optional


class PolicyNetwork:
    """
    Rede de política para PPO.
    
    Implementa uma política estocástica que mapeia estados para
    distribuições de probabilidade sobre ações.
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
        
        # Inicialização
        self.W1 = np.random.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, action_dim) * 0.01  # Inicialização pequena para política
        self.b3 = np.zeros(action_dim)
    
    def _tanh(self, x: np.ndarray) -> np.ndarray:
        """Função de ativação tanh."""
        return np.tanh(x)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Função softmax."""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def forward(self, state: np.ndarray) -> np.ndarray:
        """
        Calcula probabilidades de ação.
        
        Args:
            state: Estado de entrada
            
        Returns:
            Probabilidades para cada ação
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        
        # Camadas ocultas com tanh
        h1 = self._tanh(state @ self.W1 + self.b1)
        h2 = self._tanh(h1 @ self.W2 + self.b2)
        
        # Camada de saída com softmax
        logits = h2 @ self.W3 + self.b3
        probs = self._softmax(logits)
        
        return probs.squeeze() if probs.shape[0] == 1 else probs
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float]:
        """
        Amostra uma ação da política.
        
        Args:
            state: Estado atual
            
        Returns:
            action: Ação amostrada
            log_prob: Log-probabilidade da ação
        """
        probs = self.forward(state)
        action = np.random.choice(self.action_dim, p=probs)
        log_prob = np.log(probs[action] + 1e-10)
        return action, log_prob
    
    def evaluate(self, states: np.ndarray, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Avalia ações sob a política atual.
        
        Args:
            states: Batch de estados
            actions: Batch de ações
            
        Returns:
            log_probs: Log-probabilidades das ações
            entropy: Entropia da política
        """
        probs = self.forward(states)
        
        # Garante que probs seja 2D
        if probs.ndim == 1:
            probs = probs.reshape(1, -1)
        
        # Log-probabilidade das ações tomadas
        log_probs = np.log(probs[np.arange(len(actions)), actions] + 1e-10)
        
        # Entropia
        entropy = -np.sum(probs * np.log(probs + 1e-10), axis=-1)
        
        return log_probs, entropy


class ValueNetwork:
    """
    Rede de valor (crítico) para PPO.
    
    Estima o valor V(s) de cada estado.
    """
    
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        """
        Args:
            state_dim: Dimensão do espaço de estados
            hidden_dim: Dimensão das camadas ocultas
        """
        self.W1 = np.random.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, 1) * np.sqrt(2.0 / hidden_dim)
        self.b3 = np.zeros(1)
    
    def _tanh(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)
    
    def forward(self, state: np.ndarray) -> np.ndarray:
        """
        Estima o valor do estado.
        
        Args:
            state: Estado de entrada
            
        Returns:
            Valor estimado V(s)
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        
        h1 = self._tanh(state @ self.W1 + self.b1)
        h2 = self._tanh(h1 @ self.W2 + self.b2)
        value = h2 @ self.W3 + self.b3
        
        return value.squeeze()


class PPOAgent:
    """
    Agente PPO (Proximal Policy Optimization).
    
    Implementa:
    - Clipped surrogate objective
    - Generalized Advantage Estimation (GAE)
    - Entropia para exploração
    
    Attributes:
        state_dim: Dimensão do espaço de estados
        action_dim: Número de ações discretas
    """
    
    def __init__(self, state_dim: int, action_dim: int,
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_epsilon: float = 0.2,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 max_grad_norm: float = 0.5,
                 n_epochs: int = 4,
                 batch_size: int = 64,
                 hidden_dim: int = 64):
        """
        Args:
            state_dim: Dimensão do espaço de estados
            action_dim: Número de ações possíveis
            learning_rate: Taxa de aprendizado
            gamma: Fator de desconto
            gae_lambda: Lambda para GAE
            clip_epsilon: Epsilon para clipping do PPO
            entropy_coef: Coeficiente de entropia
            value_coef: Coeficiente da perda de valor
            max_grad_norm: Norma máxima do gradiente
            n_epochs: Número de épocas por atualização
            batch_size: Tamanho do mini-batch
            hidden_dim: Dimensão das camadas ocultas
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        
        # Redes
        self.policy = PolicyNetwork(state_dim, action_dim, hidden_dim)
        self.value = ValueNetwork(state_dim, hidden_dim)
        
        # Buffers de trajetória
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.log_probs: List[float] = []
        self.dones: List[bool] = []
        
        # Estatísticas
        self.episode_rewards: List[float] = []
        self.train_steps = 0
    
    def select_action(self, state: np.ndarray) -> int:
        """
        Seleciona uma ação usando a política atual.
        
        Args:
            state: Estado atual
            
        Returns:
            Ação selecionada
        """
        action, log_prob = self.policy.get_action(state)
        value = self.value.forward(state)
        
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        
        return action
    
    def store_reward(self, reward: float, done: bool):
        """Armazena recompensa e flag de término."""
        self.rewards.append(reward)
        self.dones.append(done)
    
    def _compute_gae(self, last_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula vantagens usando GAE (Generalized Advantage Estimation).
        
        Args:
            last_value: Valor do último estado
            
        Returns:
            advantages: Vantagens calculadas
            returns: Retornos calculados
        """
        n = len(self.rewards)
        advantages = np.zeros(n)
        returns = np.zeros(n)
        
        # Calcula de trás para frente
        gae = 0
        next_value = last_value
        
        for t in reversed(range(n)):
            delta = self.rewards[t] + self.gamma * next_value * (1 - self.dones[t]) - self.values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[t]) * gae
            advantages[t] = gae
            returns[t] = gae + self.values[t]
            next_value = self.values[t]
        
        return advantages, returns
    
    def update(self, last_state: np.ndarray) -> dict:
        """
        Atualiza a política usando PPO.
        
        Args:
            last_state: Último estado da trajetória
            
        Returns:
            Dicionário com métricas de treinamento
        """
        if len(self.rewards) == 0:
            return {}
        
        # Calcula vantagens
        last_value = self.value.forward(last_state)
        advantages, returns = self._compute_gae(last_value)
        
        # Normaliza vantagens
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # Converte para arrays
        states = np.array(self.states)
        actions = np.array(self.actions)
        old_log_probs = np.array(self.log_probs)
        
        # Métricas
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        
        # Múltiplas épocas de atualização
        n_samples = len(states)
        indices = np.arange(n_samples)
        
        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = indices[start:end]
                
                # Batch
                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                # Avalia ações sob política atual
                new_log_probs, entropy = self.policy.evaluate(batch_states, batch_actions)
                
                # Ratio
                ratio = np.exp(new_log_probs - batch_old_log_probs)
                
                # Surrogate loss clipped
                surr1 = ratio * batch_advantages
                surr2 = np.clip(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -np.mean(np.minimum(surr1, surr2))
                
                # Value loss
                values = self.value.forward(batch_states)
                value_loss = np.mean((values - batch_returns) ** 2)
                
                # Entropia
                entropy_loss = -np.mean(entropy)
                
                # Perda total
                total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Atualização simplificada (sem gradientes explícitos)
                # Em produção, usar autograd (PyTorch/JAX)
                self._simple_policy_update(batch_states, batch_actions, batch_advantages)
                self._simple_value_update(batch_states, batch_returns)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy += np.mean(entropy)
        
        # Limpa buffers
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
        self.train_steps += 1
        
        n_updates = self.n_epochs * (n_samples // self.batch_size + 1)
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates
        }
    
    def _simple_policy_update(self, states: np.ndarray, actions: np.ndarray, 
                               advantages: np.ndarray):
        """
        Atualização simplificada da política usando policy gradient.
        
        Nota: Esta é uma implementação didática simplificada. Para produção,
        use PyTorch ou TensorFlow que fornecem autograd completo.
        
        A atualização aproxima: θ += α * advantage * ∇_θ log π(a|s)
        onde ∇_θ log π(a|s) = ∇_θ log softmax(logits)[a]
        """
        # Forward para obter probabilidades
        probs = self.policy.forward(states)
        
        # Garante que probs seja 2D
        if probs.ndim == 1:
            probs = probs.reshape(1, -1)
        
        # Atualização aproximada usando gradiente de log-probabilidade
        # Para softmax: ∂log(p_a)/∂logit_i = 1(i=a) - p_i
        for i in range(len(states)):
            # Gradiente do log softmax em relação aos logits
            grad_logits = -probs[i].copy()  # -p para todas as ações
            grad_logits[actions[i]] += 1.0  # +1 para a ação tomada
            grad_logits *= advantages[i]     # Escala pela vantagem
            
            # Calcula ativações intermediárias
            h1 = self.policy._tanh(states[i:i+1] @ self.policy.W1 + self.policy.b1)
            h2 = self.policy._tanh(h1 @ self.policy.W2 + self.policy.b2)
            
            # Atualiza apenas a última camada (simplificação)
            self.policy.W3 += self.learning_rate * 0.01 * h2.T @ grad_logits.reshape(1, -1)
            self.policy.b3 += self.learning_rate * 0.01 * grad_logits
    
    def _simple_value_update(self, states: np.ndarray, returns: np.ndarray):
        """
        Atualização simplificada da rede de valor usando gradiente de MSE.
        
        Nota: Implementação didática que atualiza apenas a última camada.
        """
        values = self.value.forward(states)
        
        # Garante que values seja 1D
        if values.ndim == 0:
            values = np.array([values])
        
        error = returns - values
        
        # Gradiente simplificado (apenas última camada)
        for i in range(len(states)):
            h1 = self.value._tanh(states[i:i+1] @ self.value.W1 + self.value.b1)
            h2 = self.value._tanh(h1 @ self.value.W2 + self.value.b2)
            
            # ∂MSE/∂W3 = -2 * error * h2
            self.value.W3 += self.learning_rate * 0.1 * error[i] * h2.T
            self.value.b3 += self.learning_rate * 0.1 * error[i]
    
    def get_stats(self) -> dict:
        """Retorna estatísticas do agente."""
        return {
            'train_steps': self.train_steps,
            'avg_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0,
            'buffer_size': len(self.states)
        }


class SimpleEnvironmentContinuous:
    """
    Ambiente simples para demonstração do PPO.
    """
    
    def __init__(self):
        self.state_dim = 4  # [posição, velocidade, ângulo, velocidade_angular]
        self.action_dim = 3  # [força -, nada, força +]
        self.dt = 0.02
        self.max_steps = 200
        
        self.state = None
        self.steps = 0
    
    def reset(self) -> np.ndarray:
        """Reseta o ambiente."""
        self.state = np.array([
            np.random.uniform(-0.5, 0.5),
            np.random.uniform(-0.5, 0.5),
            np.random.uniform(-0.2, 0.2),
            np.random.uniform(-0.2, 0.2)
        ])
        self.steps = 0
        return self.state.copy()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Executa um passo no ambiente."""
        force = (action - 1) * 1.0
        
        pos, vel, angle, ang_vel = self.state
        
        # Dinâmica simplificada
        g = 9.81
        m_c = 1.0  # massa do carrinho
        m_p = 0.1  # massa do pêndulo
        l = 0.5    # comprimento
        
        # Acelerações simplificadas
        acc = force / (m_c + m_p)
        ang_acc = (g * np.sin(angle) - acc * np.cos(angle)) / l
        
        # Integração
        vel_new = vel + acc * self.dt
        pos_new = pos + vel * self.dt
        ang_vel_new = ang_vel + ang_acc * self.dt
        angle_new = angle + ang_vel * self.dt
        
        self.state = np.array([pos_new, vel_new, angle_new, ang_vel_new])
        self.steps += 1
        
        # Recompensa: manter pêndulo vertical e carrinho no centro
        reward = 1.0 - abs(angle_new) - 0.1 * abs(pos_new)
        
        # Termina se fora dos limites
        done = abs(pos_new) > 2.0 or abs(angle_new) > 0.5 or self.steps >= self.max_steps
        
        return self.state.copy(), reward, done, {}


def train_ppo_example(episodes: int = 100, update_interval: int = 20, 
                      verbose: bool = True) -> PPOAgent:
    """
    Exemplo de treinamento do PPO.
    
    Args:
        episodes: Número de episódios
        update_interval: Intervalo de atualização
        verbose: Se deve imprimir informações
        
    Returns:
        Agente treinado
    """
    env = SimpleEnvironmentContinuous()
    agent = PPOAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        learning_rate=0.001,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        n_epochs=4,
        batch_size=32,
        hidden_dim=32
    )
    
    if verbose:
        print("=" * 60)
        print("Treinamento PPO - Ambiente de Controle")
        print("=" * 60)
    
    total_steps = 0
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store_reward(reward, done)
            
            state = next_state
            total_reward += reward
            total_steps += 1
            
            # Atualiza periodicamente
            if total_steps % update_interval == 0 and len(agent.rewards) > 0:
                agent.update(state)
        
        # Atualização no final do episódio
        if len(agent.rewards) > 0:
            agent.update(state)
        
        agent.episode_rewards.append(total_reward)
        
        if verbose and (episode + 1) % 10 == 0:
            stats = agent.get_stats()
            print(f"Episódio {episode + 1:3d} | "
                  f"Recompensa: {total_reward:7.2f} | "
                  f"Média(100): {stats['avg_reward']:7.2f}")
    
    if verbose:
        print("\nTreinamento concluído!")
        print(f"Recompensa média final: {np.mean(agent.episode_rewards[-10:]):.2f}")
    
    return agent


if __name__ == "__main__":
    agent = train_ppo_example(episodes=100)
