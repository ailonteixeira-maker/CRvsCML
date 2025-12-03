# Metodologia de Comparação

Este documento descreve a metodologia utilizada para comparar controladores robustos com algoritmos de aprendizado por reforço.

## 1. Critérios de Avaliação

### 1.1 Desempenho
- **Recompensa acumulada**: Soma das recompensas obtidas durante um episódio
- **Tempo de estabilização**: Tempo necessário para atingir o estado desejado
- **Erro em regime permanente**: Erro residual após estabilização
- **Overshoot**: Ultrapassagem máxima do valor de referência

### 1.2 Robustez
- **Rejeição de perturbações**: Capacidade de manter desempenho sob distúrbios
- **Sensibilidade a incertezas**: Desempenho com parâmetros variados
- **Margem de estabilidade**: Distância do limite de instabilidade

### 1.3 Recursos Computacionais
- **Tempo de projeto/treinamento**: Tempo necessário para desenvolver o controlador
- **Tempo de execução**: Custo computacional em tempo real
- **Memória**: Uso de memória durante execução

### 1.4 Praticidade
- **Requisitos de conhecimento**: Expertise necessária para implementação
- **Transferibilidade**: Facilidade de aplicar a novos sistemas
- **Interpretabilidade**: Capacidade de entender o comportamento

## 2. Ambientes de Teste

### 2.1 Pêndulo Invertido (CartPole)
Sistema clássico de controle com:
- 4 estados: posição, velocidade, ângulo, velocidade angular
- 1 entrada: força aplicada ao carrinho
- Dinâmica não-linear

### 2.2 Outros ambientes sugeridos
- Controle de nível em tanques
- Controle de temperatura
- Manipulador robótico

## 3. Protocolo de Teste

### Para Controladores Robustos
1. Modelar o sistema matematicamente
2. Projetar o controlador usando técnicas clássicas
3. Verificar estabilidade analiticamente
4. Avaliar desempenho em simulação

### Para Aprendizado por Reforço
1. Definir ambiente e função de recompensa
2. Treinar o agente por N episódios
3. Avaliar convergência do treinamento
4. Testar o agente treinado em episódios de avaliação

## 4. Métricas Reportadas

| Métrica | Descrição |
|---------|-----------|
| Recompensa Média | Média das recompensas em episódios de avaliação |
| Desvio Padrão | Variabilidade do desempenho |
| Taxa de Sucesso | Percentual de episódios bem-sucedidos |
| Tempo de Treinamento | Tempo total de treinamento (apenas RL) |
| Custo Computacional | FLOPs ou tempo por passo |

## 5. Considerações

### Vantagens do Controle Robusto
- Garantias teóricas de estabilidade
- Determinístico e previsível
- Não requer fase de treinamento
- Bem estabelecido na indústria

### Vantagens do Aprendizado por Reforço
- Não requer modelo explícito
- Pode descobrir políticas não óbvias
- Adaptável a sistemas complexos
- Pode melhorar com mais dados

### Abordagens Híbridas Promissoras
- Inicialização de RL com controladores clássicos
- Verificação formal de políticas de RL
- RL para ajuste fino de controladores robustos
- Model-based RL combinado com controle ótimo
