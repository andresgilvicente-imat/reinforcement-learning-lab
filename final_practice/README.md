# Aprendizaje por refuerzo en un almacén

El proyecto consiste en entrenar distintos agentes de aprendizaje por refuerzo para resolver tareas de navegación, recogida y entrega de objetos en un almacén. El objetivo es completar cada tarea en el menor número de pasos posible, evitando colisiones con los obstáculos y los límites del entorno.

El proyecto se divide en dos sesiones. En la primera se utilizan métodos de aproximación lineal con SARSA y Q-learning. En la segunda se amplía el problema a tres niveles de dificultad mediante Deep Q-Network (DQN).

## Sesión 1: Navegación con SARSA y Q-learning

El agente debe desplazarse desde una posición inicial aleatoria hasta una zona objetivo, evitando los obstáculos del entorno. Dispone de cuatro acciones de movimiento y su posición pertenece a un espacio continuo.

Se implementaron los algoritmos semi-gradient SARSA y semi-gradient Q-learning utilizando **tile coding** para aproximar la función de valor Q. La representación divide el espacio en varias rejillas superpuestas y desplazadas, permitiendo compartir información entre posiciones cercanas.

La recompensa base asigna +100 al alcanzar el objetivo, -100 al chocar y -1 por cada paso. Posteriormente se incorporó potential-based reward shaping utilizando la distancia geodésica restante hasta el objetivo.

Se realizaron barridos de hiperparámetros para comparar distintas resoluciones de las rejillas, números de tilings, tasas de aprendizaje, programas de exploración y funciones de recompensa. Las configuraciones se evaluaron con varias semillas y se seleccionaron mediante una frontera de Pareto que considera tanto el número de llegadas como los pasos adicionales respecto al camino mínimo.

### Configuraciones y resultados finales

| Parámetro | SARSA | Q-learning |
|---|---:|---:|
| Tamaño de las rejillas | 12 x 20 | 12 x 16 |
| Número de tilings | 4 | 8 |
| Learning rate | 0,04 | 0,01 |
| Factor de descuento | 0,99 | 0,99 |
| Epsilon inicial | 0,2 | 0,2 |
| Epsilon final | 0,001 | 0,001 |
| Episodios de entrenamiento | 2.000 | 2.000 |
| Semilla | 1 | 2 |
| Llegadas en test | 1.000/1.000 | 1.000/1.000 |
| Colisiones en test | 0 | 0 |
| Pasos adicionales medios | 0,009 | 0,028 |

La incorporación del shaping y el ajuste de la representación permitieron acelerar el aprendizaje, reducir los pasos adicionales y eliminar las divergencias observadas en las configuraciones de Q-learning probadas con la recompensa base.

Los experimentos, configuraciones y resultados detallados se encuentran en el [README de la Sesión 1](src/sesion_1/experiments/README.md).

## Sesión 2: Recogida y entrega de objetos con DQN

El entorno representa un almacén de 10 x 10 metros con tres estanterías y tres objetos. El agente tiene un radio de 0,2 metros, comienza en una posición libre aleatoria y puede desplazarse 0,25 metros por acción.

Se desarrollaron tres niveles de dificultad creciente:

| Nivel | Objetivo |
|---|---|
| 1 | Recoger cualquiera de los tres objetos situados en posiciones fijas. |
| 2 | Recoger un objeto y entregarlo en la zona habilitada. Los objetos permanecen en posiciones fijas. |
| 3 | Recoger y entregar un objeto cuyas coordenadas cambian entre episodios. |

El agente puede recoger un objeto cuando se encuentra a una distancia máxima de 0,8 metros de su centro y no lleva otro objeto. En los niveles 2 y 3 dispone también de la acción de soltar.

Las colisiones y las entregas fuera de la zona habilitada terminan el episodio con un fallo. Las acciones de recogida fuera de alcance, recogida con carga o entrega sin carga consumen un paso sin modificar la situación. Cada episodio tiene un límite de 20.000 pasos.

Se utiliza un único agente por nivel, incluyendo las fases de recogida y entrega.

### Algoritmo de aprendizaje

Se utiliza **Deep Q-Network (DQN)** mediante Stable-Baselines3. La función de valor Q se aproxima con una red neuronal que recibe la representación del estado y devuelve un valor estimado para cada acción disponible.

La implementación incorpora las siguientes técnicas:

- **Experience replay:** almacenamiento de las últimas 100.000 transiciones para entrenar la red mediante mini-batches de 64 experiencias.
- **Target network:** copia de la red utilizada para calcular los objetivos de aprendizaje, sincronizada cada 500 pasos.
- **Retornos de tres pasos:** incorporación de varias recompensas consecutivas antes de realizar bootstrap.
- **Epsilon-greedy:** exploración mediante acciones aleatorias durante el entrenamiento, con una reducción progresiva de epsilon.
- **Transfer learning:** reutilización de los pesos aprendidos en el nivel 2 como inicialización para el nivel 3.

Durante la evaluación se utiliza una política determinista que selecciona la acción con mayor valor Q estimado.

### Ingeniería de variables

Las observaciones originales del simulador se transforman en un vector de características que recoge la información espacial y las condiciones relevantes para realizar cada tarea.

| Característica | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---:|---:|---:|
| Posición normalizada del agente | 2 | 2 | 2 |
| Desplazamientos relativos a los objetos | 6 | 6 | 6 |
| Márgenes de alcance de recogida | 3 | 3 | 3 |
| Holguras en las cuatro direcciones | 4 | 4 | 4 |
| Indicador de carga | — | 1 | 1 |
| Márgenes respecto a la zona de entrega | — | 2 | 2 |
| Indicador de recogida disponible | 1 | — | 1 |
| Indicador de posición dentro de la zona de entrega | — | — | 1 |
| **Total de variables** | **16** | **18** | **20** |

Las holguras proporcionan información sobre la proximidad de las estanterías y los límites del recinto en cada dirección de movimiento. El indicador de carga permite distinguir entre las fases de recogida y entrega.

Los indicadores binarios se introdujeron durante la segunda ronda de experimentación para representar de forma explícita las condiciones de recogida y entrega.

Todas las características se utilizan como entradas de la red neuronal. La selección de acciones corresponde exclusivamente a la DQN, sin aplicar reglas externas ni restricciones adicionales sobre las acciones disponibles.

### Función de recompensa

La recompensa base establece los siguientes valores:

| Evento | Recompensa |
|---|---:|
| Completar la tarea | +10 |
| Colisión | -12 |
| Entrega fuera de la zona | -14 |
| Movimiento válido | -0,08 |
| Acción sin efecto | -0,35 |
| Recogida intermedia en los niveles 2 y 3 | -0,08 |

En el nivel 1, recoger un objeto completa la tarea. En los niveles 2 y 3, la recompensa de éxito se obtiene al realizar correctamente la entrega.

Sobre esta recompensa base se aplica **potential-based reward shaping**:

`r' = r + gamma * Phi(s') - Phi(s)`

Se implementaron dos variantes de la función de potencial:

- **Shaping de distancia:** utiliza una estimación de la distancia restante hasta completar la tarea, teniendo en cuenta la distribución de los obstáculos y los posibles rodeos.
- **Shaping de valor:** transforma la distancia restante en una aproximación del retorno futuro descontado.

En las tareas de entrega, el potencial considera tanto la recogida como el transporte posterior hasta la zona de entrega. Una vez recogido el objeto, únicamente se considera el trabajo pendiente de transporte.

El nivel 1 utiliza shaping de distancia y los niveles 2 y 3 utilizan shaping de valor. En ambos casos se emplea el mismo factor de descuento que en DQN y se establece un potencial nulo en los estados terminales reales.

### Entrenamiento e hiperparámetros

Los tres agentes utilizan la misma arquitectura de capas ocultas, adaptando las dimensiones de entrada y salida a cada nivel.

| Parámetro | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---:|---:|---:|
| Capas ocultas | 128 x 128 | 128 x 128 | 128 x 128 |
| Variables de entrada | 16 | 18 | 20 |
| Acciones disponibles | 5 | 6 | 6 |
| Learning rate | 0,0004 | 0,0004 | 0,0002 |
| Factor de descuento | 0,99 | 0,99 | 0,99 |
| Replay buffer | 100.000 | 100.000 | 100.000 |
| Batch size | 64 | 64 | 64 |
| Retorno n-step | 3 | 3 | 3 |
| Frecuencia de entrenamiento | 2 | 2 | 2 |
| Actualización de la red objetivo | 500 | 500 | 500 |
| Epsilon inicial | 0,50 | 0,22 | 0,22 |
| Epsilon final | 0,03 | 0,03 | 0,03 |
| Pasos de entrenamiento | 240.000 | 320.000 | 400.000 |
| Checkpoint seleccionado | 180.000 | 320.000 | 360.000 |
| Semilla seleccionada | 17 | 42 | 42 |

Los niveles 1 y 2 se entrenaron desde cero. Para el nivel 3 se utilizaron los pesos del modelo del nivel 2, inicializando un nuevo optimizador y un nuevo replay buffer. El learning rate se redujo a la mitad durante la adaptación al nuevo entorno.

### Experimentación

Se realizaron 28 entrenamientos distribuidos en dos rondas experimentales. Se compararon funciones de recompensa, representaciones del estado, programas de exploración, hiperparámetros de DQN y estrategias de transferencia.

#### Primera ronda

La primera ronda incluyó 22 entrenamientos y se desarrolló siguiendo el orden de dificultad de los tres niveles.

En el nivel 1, la incorporación del reward shaping aumentó la tasa de éxito en validación del 31,2 % al 84,4 %, manteniendo la misma semilla y el mismo presupuesto de 120.000 interacciones. Posteriormente se ajustaron los hiperparámetros de DQN y el programa de exploración.

En el nivel 2, la configuración con recompensa base no consiguió completar ninguna entrega en validación. Se probaron shaping de distancia, retornos de cinco pasos y shaping de valor. La configuración seleccionada combinó retornos de tres pasos, shaping de valor y una menor exploración inicial.

En el nivel 3 se compararon tres estrategias de entrenamiento:

| Estrategia | Éxito medio en selección |
|---|---:|
| Entrenamiento desde cero | 94,06 % |
| Transferencia desde el nivel 2 | 93,13 % |
| Transferencia con learning rate reducido | 98,75 % |

La primera evaluación independiente se realizó sobre 384 escenarios por nivel y obtuvo 381, 375 y 378 éxitos, respectivamente, sin registrar colisiones.

#### Segunda ronda

Se analizaron individualmente los 18 episodios fallidos de la primera evaluación. Los principales problemas fueron ciclos de movimiento cerca de los objetos, intentos repetidos de recogida fuera de alcance y entregas realizadas inmediatamente fuera de la zona habilitada.

A partir de estos resultados se añadió la representación con indicadores binarios y se realizaron seis entrenamientos adicionales, utilizando dos semillas por nivel.

| Nivel | Original | Binaria, semilla 42 | Binaria, semilla 17 | Modelo seleccionado |
|---|---:|---:|---:|---|
| 1 | 506/512 | 509/512 | 509/512 | Binaria, semilla 17 |
| 2 | 499/512 | 480/512 | 510/512 | Original, semilla 42 |
| 3 | 500/512 | 508/512 | 502/512 | Binaria, semilla 42 |

La representación binaria se incorporó a los modelos definitivos de los niveles 1 y 3. En el nivel 2 se mantuvo la representación original, debido a la mayor variabilidad de los resultados y a las colisiones observadas en las nuevas configuraciones durante la selección.

### Metodología de evaluación

En ambas sesiones se utilizan conjuntos independientes de escenarios para el entrenamiento, la validación, la selección de configuraciones y el test final.

La validación periódica permite seleccionar el mejor checkpoint de cada entrenamiento. Posteriormente, los modelos se comparan sobre un conjunto común de selección. El test definitivo se realiza una vez fijados los modelos y sus configuraciones.

Para medir la eficiencia de los agentes se utiliza **BFS (Breadth-First Search)**, que calcula el mínimo número de acciones necesarias para completar cada escenario respetando las reglas del simulador.

En los niveles de entrega, el cálculo incluye tanto el desplazamiento como las acciones de recogida y entrega. BFS se utiliza exclusivamente como referencia de evaluación y no interviene en el entrenamiento ni en la política del agente.

Las principales métricas son:

- Tasa de éxito.
- Número de colisiones, entregas fallidas y truncamientos.
- Número medio de pasos.
- Pasos adicionales respecto al camino mínimo.
- Porcentaje de trayectorias óptimas.
- Eficiencia global, calculada como la media de la relación entre los pasos mínimos y los pasos realizados, asignando una eficiencia de cero a los episodios fallidos.

### Resultados finales

Los modelos definitivos se evaluaron sobre 1.000 escenarios independientes por nivel, utilizando el límite de 20.000 pasos por episodio.

| Métrica | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---:|---:|---:|
| Episodios evaluados | 1.000 | 1.000 | 1.000 |
| Éxitos | 992 | 971 | 988 |
| **Tasa de éxito** | **99,2 %** | **97,1 %** | **98,8 %** |
| Colisiones | 0 | 0 | 0 |
| Entregas fallidas | — | 18 | 0 |
| Truncamientos | 8 | 11 | 12 |
| Pasos medios en éxitos | 12,860 | 38,878 | 38,886 |
| Pasos mínimos medios en éxitos | 12,495 | 37,449 | 35,366 |
| Pasos adicionales medios | 0,365 | 1,429 | 3,519 |
| Trayectorias óptimas | 808 | 431 | 517 |
| **Eficiencia global** | **96,68 %** | **93,67 %** | **90,94 %** |

En conjunto, los agentes completaron correctamente 2.951 de los 3.000 episodios evaluados, sin registrar ninguna colisión.

La comparación entre los modelos originales y los definitivos muestra las siguientes mejoras:

| Métrica | Nivel 1 | Nivel 3 |
|---|---:|---:|
| Tasa de éxito | 98,7 % → 99,2 % | 97,4 % → 98,8 % |
| Truncamientos | 13 → 8 | 25 → 12 |
| Pasos adicionales medios | 1,318 → 0,365 | 3,984 → 3,519 |
| Trayectorias óptimas | 428 → 808 | 342 → 517 |
| Eficiencia global | 88,43 % → 96,68 % | 88,60 % → 90,94 % |

Las principales limitaciones de los agentes definitivos son los bloqueos provocados por ciclos de movimiento o acciones repetidas sin efecto, además de las entregas fuera de zona que persisten en el nivel 2.

## Organización del proyecto

```text
src/
├── sesion_1/
│   ├── agente.py
│   ├── env.py
│   ├── sarsa.py
│   ├── q_learning.py
│   ├── recompensa.py
│   ├── entrenamiento.py
│   ├── evaluacion.py
│   ├── main.py
│   └── experiments/
│       ├── README.md
│       └── resultados/
│
└── sesion_2/
    ├── agente.py
    ├── env.py
    ├── recompensa.py
    ├── entrenamiento.py
    ├── evaluacion.py
    ├── graficas.py
    ├── main.py
    └── experiments/
        ├── README.md
        ├── seleccionar.py
        ├── cierre.py
        ├── eficiencia.py
        ├── diagnostico.py
        ├── auditar_colocaciones.py
        ├── graficas_cierre.py
        ├── empaquetar_cierre.py
        └── resultados/
```

Los módulos principales contienen la implementación de los agentes, las recompensas, el entrenamiento y la evaluación. Las carpetas `experiments/` contienen los procedimientos de experimentación, selección de configuraciones, análisis de resultados y generación de gráficas.

Las carpetas `resultados/` almacenan los modelos entrenados, configuraciones, métricas, curvas de aprendizaje y grabaciones de los experimentos realizados.

## Dependencias y ejecución

El proyecto está desarrollado en Python y utiliza principalmente NumPy, Gymnasium, Matplotlib, Stable-Baselines3, PyTorch y Pillow.

Los comandos de entrenamiento, evaluación y visualización, junto con las configuraciones y las instrucciones de reproducción, se encuentran en la documentación técnica de cada sesión:

- [Sesión 1: experimentos y reproducción](src/sesion_1/experiments/README.md).
- [Sesión 2: experimentos y reproducción](src/sesion_2/experiments/README.md).

## Resultados y recursos

| Recurso | Contenido |
|---|---|
| [Curvas de aprendizaje de la Sesión 1](src/sesion_1/experiments/resultados/curvas.png) | Comparación de SARSA y Q-learning con y sin shaping. |
| [Frontera de Pareto](src/sesion_1/experiments/resultados/pareto.png) | Selección de configuraciones de la Sesión 1. |
| [Test definitivo de la Sesión 1](src/sesion_1/experiments/resultados/final_test_v2_shaping.csv) | Resultados de SARSA y Q-learning. |
| [Resultados del nivel 1](src/sesion_2/experiments/resultados/cierre-v2/entorno_1/test/comparacion.png) | Comparación de los modelos original y definitivo. |
| [Resultados del nivel 2](src/sesion_2/experiments/resultados/cierre-v2/entorno_2/test/comparacion.png) | Evaluación del modelo definitivo. |
| [Resultados del nivel 3](src/sesion_2/experiments/resultados/cierre-v2/entorno_3/test/comparacion.png) | Comparación de los modelos original y definitivo. |
| [Resumen del test definitivo](src/sesion_2/experiments/resultados/cierre-v2/entrega-sesion2/resumen_test.csv) | Métricas finales de los tres niveles. |
| [Paquete reproducible de la Sesión 2](src/sesion_2/experiments/resultados/cierre-v2/entrega-sesion2.zip) | Modelos definitivos, configuraciones, métricas, gráficas, grabaciones e instrucciones de ejecución. |