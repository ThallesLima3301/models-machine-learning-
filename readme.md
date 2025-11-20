# 📘 README – Pipeline Profissional de Machine Learning para Previsão de Alta Venda

<h2> 🎯 Objetivo do Projeto</h2>

Este projeto foi criado para construir um pipeline profissional e completo de Machine Learning usando um dataset de vendas (Vendas.xlsx).
O foco principal é prever automaticamente se uma venda será “Alta” ou não, com base em atributos do produto e informações históricas.
A ideia não era apenas treinar modelos, mas sim construir um ecossistema real de Data Science, incluindo:


## 🛠️ Funcionalidades Implementadas

| ✅ | **Funcionalidade** | **Benefício** |
|---|-------------------|---------------|
| 🔧 | Pré-processamento avançado | Dados limpos e padronizados |
| 🛡️ | Prevenção de data leakage | Resultados confiáveis |
| 📊 | Pipelines escaláveis | Processo reproduzível |
| 🔍 | Validação cruzada | Avaliação robusta |
| ⚙️ | GridSearch profissional | Hiperparâmetros otimizados |
| 📈 | Métricas de avaliação completas | Análise multidimensional |
| 🔎 | Explicabilidade (SHAP) | Transparência do modelo |
| 🎨 | Plots profissionais | Visualização automática |
| 🚀 | Exportação para produção | Pronto para deploy |


Ou seja: um projeto completo, do Excel ao deploy do modelo.

# 🔍 Por que eu fiz isso?
Eu desenvolvi esse pipeline por três motivos principais:
✔ 1. Aprender Machine Learning na prática
Não apenas colocar um .fit() mas entender o processo de ponta a ponta, como um cientista de dados faria é essa área q eu estou interessado.

✔ 2. Estruturar um workflow real de Data Science
Um pipeline bem organizado permite:

Reprodutibilidade, Escalabilidade, Treinamento limpo e padronizado e Comparações justas entre modelos


eu imagino que seja algo semelhante a isso  que as empresas usam em projetos reais.

# ✔ 3. Criar uma base sólida para análises futuras (Power BI + IA)

A ideia é integrar Machine Learning com:
Painéis no Power BI, Explicabilidade por SHAP e 
Scores em tempo real.

Ou seja: transformar previsão de vendas em decisões acionáveis.

<h2> 📚 O que eu aprendi com esse projeto </h2>
# 🔧 1. Engenharia de Features profissional

Remover features que geram leakage (ex: ValorTotal)

🧼 2. Pré-processamento com ColumnTransformer

One-Hot Encoding para categorias, StandardScaler para variáveis numéricas.


Pipeline unificado → sem gambiarra → pronto para produção


<h2> 📊 3. Avaliação profissional</h2>


Validação cruzada estratificada 5-fold


Métricas completas (accuracy, precision, recall, F1, AUC) Matriz de confusão Curvas ROC


# 🤖 4. Comparação entre vários modelos


Logistic Regression Decision Tree Random Forest XGBoost


E ainda:
Melhores hiperparâmetros com GridSearchCV
Salvando modelos otimizados em models/


<h2>🔥 5. Explicabilidade com SHAP</h2>
Aprendi como:

SHAP funciona com modelos baseados em árvores Como interpretar impacto das features Como exportar gráficos automáticos


<h2>📦 6. Organização profissional do projeto</h2>

Script completo e automatizado, Processo reproduzível do zero

# 🧠 Para que isso serve? (Aplicações reais)
✔ Previsão de demanda

✔ Previsão de ticket médio

✔ Sugerir promoções para produtos de baixa saída

✔ Identificar padrões que influenciam vendas

✔ Automatizar decisões de negócio

✔ Criar dashboards inteligentes com Power BI + IA
Esse tipo de pipeline é a base de: Sistemas de recomendação Otimização de estoque Modelos preditivos em marketing Forecasting empresarial.


# 📊 Próximas melhorias (Roadmap Turbo 🚀)
A ideia agora é criar a VERSÃO CORRIGIDA + TURBO do pipeline, incluindo técnicas avançadas de modelagem e balanceamento.

🔥 1. SMOTE


Balancear o dataset usando oversampling inteligente


Reduzir viés do modelo para a classe majoritária


Melhorar recall e F1


<h2>⚖️ 2. Class Weights </h2>


Adicionar pesos automáticos para classes desbalanceadas


RandomForest + XGBoost + LogisticRegression com weights


<h2>📉 3. Oversampling / Undersampling combinados</h2>


Testar RandomOverSampler


Testar RandomUnderSampler


Pipeline com imbalanced-learn


<h2>🎯 4. Threshold Tuning</h2>


Ajustar o threshold de classificação


Otimizar recall, precisão ou F1 conforme a necessidade


<h2>🧠 5. Novo GridSearch avançado</h2>


Busca por:


max_depth


min_samples_leaf


subsample


colsample_bytree


learning_rate


n_estimators




Avaliação com múltiplas métricas


<h2>📈 6. Gráficos profissionais</h2>


Feature importances horizontais


Curvas Precision-Recall


KS-Statistic


Calibration curve


Distribuição dos scores


<h2>🤝 7. Integração com Power BI</h2>
Vou gerar:


CSV de previsões


CSV de probabilidades


Feature importances


Indicadores do modelo


Tudo integrado ao Power BI para análises interativas e explicabilidade visual.

<h2>🏭 8. Modelo final pronto para produção</h2>


Exportação com joblib


Versão final em /models/modelo_final.joblib


API usando FastAPI ou Lambda AWS (se quiser)



# 🚀 Conclusão
Este projeto não é apenas um script:
É a base de um sistema profissional de previsão de vendas.

Eu aprendi:
Preprocessamento real, Evitar leakage, Comparar modelos, GridSearch avançado, SHAP para explicabilidade, Geração automática de gráficos, Salvar modelos para produção


melhorias que irei fazer
🔥 Versão Corrigida + Turbo do Pipeline de Machine Learning
Com:

✔ SMOTE

✔ Class Weights

✔ Oversampling + Undersampling

✔ Threshold Tuning

✔ Plots avançados

✔ Novo GridSearch

✔ Score final para Power BI

✔ Modelo pronto para produção