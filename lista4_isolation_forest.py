# Lista 4 - Deteccao de Anomalias com Isolation Forest
# Disciplina: Machine Learning
# Aluno: [Seu Nome]

# importando as bibliotecas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# carregando o dataset de logs de acesso
df = pd.read_csv('acessos_sistema.csv')

# visualizando os dados
print("Primeiras linhas do dataset:")
print(df.head(10))
print()

print("Informacoes gerais:")
df.info()
print()

print("Estatisticas basicas:")
print(df.describe())
print()

# verificando valores nulos
print("Valores nulos:")
print(df.isnull().sum())
print()

# pre-processamento - normalizando os dados
# o Isolation Forest funciona melhor com dados na mesma escala
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

print("Pre-processamento concluido!")
print()

# treinando o modelo Isolation Forest
# contamination = 0.1 significa que esperamos que ~10% dos dados sejam anomalos
modelo_if = IsolationForest(contamination=0.1, random_state=42)
modelo_if.fit(X_scaled)

# fazendo as previsoes
# o modelo retorna 1 para normal e -1 para anomalia
df['resultado'] = modelo_if.predict(X_scaled)
df['classificacao'] = df['resultado'].map({1: 'Normal', -1: 'Anomalo'})

# vendo quantos ficaram em cada categoria
print("Resultado da classificacao:")
print(df['classificacao'].value_counts())
print()

# separando os normais dos anomalos pra comparar
normais = df[df['resultado'] == 1].drop(columns=['resultado', 'classificacao'])
anomalos = df[df['resultado'] == -1].drop(columns=['resultado', 'classificacao'])

print("=== Medias dos acessos NORMAIS ===")
print(normais.mean().round(2))
print()

print("=== Medias dos acessos ANOMALOS ===")
print(anomalos.mean().round(2))
print()

# listando os registros anomalos
print("=== Registros classificados como ANOMALOS ===")
print(df[df['resultado'] == -1].drop(columns=['resultado', 'classificacao']).to_string())
print()

# visualizacao 1 - comparando distribuicao das variaveis entre normais e anomalos
colunas = ['hora_acesso', 'duracao_sessao_min', 'numero_tentativas_login',
           'ip_diferente_habitual', 'quantidade_paginas_acessadas']

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, col in enumerate(colunas):
    axes[i].hist(normais[col], bins=15, alpha=0.6, color='steelblue', label='Normal')
    axes[i].hist(anomalos[col], bins=15, alpha=0.6, color='red', label='Anomalo')
    axes[i].set_title(col)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

axes[-1].axis('off')
plt.suptitle('Comparacao: Acessos Normais vs Anomalos', fontsize=14)
plt.tight_layout()
plt.savefig('distribuicao_anomalias.png')
plt.show()

# visualizacao 2 - scatter plot tentativas de login vs duracao
plt.figure(figsize=(9, 6))
for label, cor in [('Normal', 'steelblue'), ('Anomalo', 'red')]:
    sub = df[df['classificacao'] == label]
    plt.scatter(sub['numero_tentativas_login'], sub['duracao_sessao_min'],
                c=cor, label=label, alpha=0.7, s=60)

plt.xlabel('Numero de Tentativas de Login')
plt.ylabel('Duracao da Sessao (min)')
plt.title('Tentativas de Login vs Duracao - Normal x Anomalo')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('scatter_anomalias.png')
plt.show()

# visualizacao 3 - hora do acesso por categoria
plt.figure(figsize=(9, 5))
for label, cor in [('Normal', 'steelblue'), ('Anomalo', 'red')]:
    sub = df[df['classificacao'] == label]
    plt.scatter(sub.index, sub['hora_acesso'], c=cor, label=label, alpha=0.7)

plt.xlabel('Indice do Registro')
plt.ylabel('Hora do Acesso')
plt.title('Horario de Acesso por Classificacao')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('hora_acesso_anomalias.png')
plt.show()

print("""
=== Respostas as Questoes de Reflexao ===

1. Padroes normais:
   Acessos durante horario comercial, duracao de sessao moderada,
   poucas tentativas de login (1 ou 2), uso do IP habitual e
   quantidade razoavel de paginas acessadas.

2. Caracteristicas dos anomalos:
   Alto numero de tentativas de login, IP diferente do habitual,
   horarios atipicos (madrugada ou muito cedo) e duracoes de
   sessao fora da media (muito curtas ou muito longas).

3. Todas as anomalias sao problemas de seguranca?
   Nao necessariamente. Um funcionario em viagem pode usar
   um IP diferente. Alguem trabalhando até tarde pode acessar
   em horario incomum. O modelo apenas sinaliza, nao confirma.

4. Falsos positivos possiveis:
   - Usuario em viagem com IP diferente
   - Troca de senha gerando varias tentativas legitimas
   - Pico de trabalho causando sessao longa em horario atipico

5. Uso em sistema real:
   O modelo pode gerar alertas automaticos para a equipe de
   seguranca avaliar manualmente, sem bloquear o acesso direto.
   Isso economiza tempo e reduz riscos sem prejudicar usuarios legítimos.
""")
