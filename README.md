# Reinforcement Learning Lab

Repositorio de prácticas de la asignatura **Aprendizaje por Refuerzo** del grado en Ingeniería Matemática e Inteligencia Artificial (IMAT), Universidad Pontificia Comillas – ICAI, curso 2026-27.

## Contenido

| Práctica | Descripción | Enlaces |
|---|---|---|
| **Lab 1** | Programación dinámica: *Policy Iteration* y *Value Iteration* sobre el entorno tabular *Jump To The Goal*, en sus versiones determinista y estocástica. | [Código](lab1/) · [Memoria](lab1/RL_LAB_1_JG_JC_AG.pdf) · [Enunciado](lab1/P1_RL_IMAT_2627.pdf) |
| **Lab 2** | Métodos sin modelo: SARSA y Q-learning tabulares sobre el mismo entorno, con análisis de hiperparámetros y exploración. | [Código](lab2/) · [Memoria](lab2/Proyecto_LaTeX_P2/RL_LAB_2_JC_AG_JG.pdf) · [Enunciado](lab2/report/P2_RL_IMAT_2627.pdf) |
| **Proyecto final** | Agentes para navegación, recogida y entrega de objetos en un almacén: SARSA y Q-learning semi-gradiente con *tile coding* (sesión 1) y DQN en tres niveles de dificultad (sesión 2). | [Proyecto](final_practice/) · [Cuaderno de laboratorio](final_practice/docs/cuaderno_laboratorio.pdf) · [Presentación](final_practice/docs/presentaci%C3%B3n.pdf) |

## Requisitos

Python 3.10 o superior. Desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
```

Las instrucciones de ejecución de cada práctica se encuentran en sus respectivos scripts `main.py` y, en el proyecto final, en su [README](final_practice/README.md).
