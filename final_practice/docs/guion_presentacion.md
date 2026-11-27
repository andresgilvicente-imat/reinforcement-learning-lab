# Guion de la presentación

Generado por `docs/slides/build_slides.py` (las mismas frases están en las notas del orador del PPTX).

| # | Diapositiva | Tiempo |
|---|---|---|
| 1 | Portada | 0:10 |
| 2 | Dos sesiones, un mismo robot | 0:20 |
| 3 | Aprender de cada paso: Sarsa y Q-learning | 0:25 |
| 4 | Qué ve el agente: rejillas superpuestas (tile coding) | 0:15 |
| 5 | La clave: una pista en cada paso (reward shaping) | 0:25 |
| 6 | Resultado: 1000 de 1000 llegadas, 8 veces más rápido | 0:20 |
| 7 | Sesión 1 en cifras: MDP, hiperparámetros y test | 0:15 (recortable) |
| 8 | Sesión 2: tres niveles, cada uno más difícil | 0:20 |
| 9 | Método: un cambio cada vez, medido con datos nuevos | 0:15 |
| 10 | Qué ve el agente: 16–20 números diseñados a mano | 0:30 |
| 11 | Qué premiamos: entregar rápido y sin chocar | 0:15 |
| 12 | La misma pista que en la sesión 1, ahora en dos fases | 0:25 |
| 13 | El algoritmo: DQN, Q-learning con una red neuronal | 0:35 |
| 14 | Hiperparámetros: misma red, distinto ritmo por nivel | 0:15 |
| 15 | Nivel 1: solo cambiar la recompensa, del 31 % al 84 % | 0:20 |
| 16 | Nivel 2: el premio está demasiado lejos | 0:30 |
| 17 | Nivel 3: reutilizar el nivel 2, como un fine-tuning | 0:25 |
| 18 | Mirar los fallos uno a uno: le cuestan las fronteras | 0:25 |
| 19 | Así aprendieron los modelos finales: éxito y choques | 0:25 (recortable) |
| 20 | Recompensa y duración durante el entrenamiento | 0:20 (recortable) |
| 21 | Resultado final: 1.000 escenarios nuevos por nivel | 0:25 |
| 22 | Vídeos: un éxito y un fallo por nivel | 0:20 |
| 23 | Rápido y cerca del camino más corto | 0:20 |
| 24 | Dificultades que nos encontramos | 0:25 |
| 25 | Conclusiones: lo que nos llevamos | 0:30 |
| 26 | Anexo A · Nivel 3, original frente a elegido | anexo |
| 27 | Anexo B · Sesión 1, frontera de Pareto | anexo |

**Total: 9:10** (límite 8:00)

## 1 · Portada (0:10)

> Buenas somos ... , y os vamos a explicar el como hemos orientado nuestras sesiones, donde acabamos enseñando al robor a coger y entregar objetos en un almacen, pero que realmente puede ser escalable a más cosas. (dar ejemplos)

## 2 · Dos sesiones, un mismo robot (0:20)

> El proyecto se dividia en 2 partes. En la priemra simplemente teniamos que llegar a una zona sin chocarnos, con métodos lineales. Y luego en la sesión 2 tenemos que coger un objeto y llevalo a la zona, con distintos niveles, y ahi usamos redes neuronales.

## 3 · Aprender de cada paso: Sarsa y Q-learning (0:25)

> Explicar aqui la diferencia entre sarsa y q learning o algo asi

> Los dos algoritmos corrigen su estimación Q en cada paso. Alfa es cuánto corregimos, gamma cuánto pesa el futuro y r la recompensa. La única diferencia es este término: Sarsa mira la acción que de verdad va a tomar; Q-learning, la mejor posible. Y épsilon es la probabilidad de explorar al azar.

## 4 · Qué ve el agente: rejillas superpuestas (tile coding) (0:15)

> Explicar un poco y tal, y ns si tenemos que explicar lo nuestro

> Como la posición es continua, partimos el plano en casillas y superponemos varias rejillas desplazadas. Cada posición activa una casilla por rejilla, y posiciones cercanas comparten lo aprendido. Es una aproximación lineal.

## 5 · La clave: una pista en cada paso (reward shaping) (0:25)

> Explicar

> Con solo premio al final y −1 por paso, Q-learning divergía en 30 de 180 configuraciones. Le añadimos una pista: Φ es menos la distancia que falta hasta la meta. Si un paso me acerca, gano; si me aleja, pierdo. Como es una diferencia de potenciales, a lo largo del episodio se cancela y no cambia cuál es la mejor política: solo ayuda a encontrarla antes.

## 6 · Resultado: 1000 de 1000 llegadas, 8 veces más rápido (0:20)

> Con la pista, el agente aprende en unos 150 episodios en lugar de 1.200, y en el test final los dos algoritmos llegan en las 1000 posiciones, a menos de 0,03 pasos del camino más corto. Esa idea, la recompensa con pista, es la que nos llevamos a la sesión 2.

## 7 · Sesión 1 en cifras: MDP, hiperparámetros y test (0:15 (recortable))

> En resumen, la sesión 1: estado continuo x, y codificado con rejillas; cuatro movimientos; más cien al llegar, menos cien al chocar y menos uno por paso, más la pista. Dos mil episodios con gamma 0,99 y exploración de 0,2 a 0,001. Los dos agentes llegaron en las mil posiciones de test sin chocar.

## 8 · Sesión 2: tres niveles, cada uno más difícil (0:20)

> En la sesión 2 hay tres niveles. En el 1 basta con coger un objeto. En el 2 hay que llevarlo a la zona verde y soltarlo. En el 3, lo mismo, pero los objetos cambian de sitio en cada episodio. Si choca, pierde. Los resolvimos en orden, como piden las pautas.

## 9 · Método: un cambio cada vez, medido con datos nuevos (0:15)

> Para cada nivel seguimos el mismo ciclo: entrenar, mirar por qué falla, cambiar una sola cosa y volver a medir. Elegimos con un conjunto de escenarios y damos el resultado con otro distinto que no tocamos hasta el final, para no engañarnos. 28 entrenamientos en total.

## 10 · Qué ve el agente: 16–20 números diseñados a mano (0:30)

> No le damos la imagen: diseñamos las variables. La red ve dónde está, a qué distancia queda cada objeto y cuánto le falta para alcanzarlo, cuánto hueco tiene en cada dirección para no chocar, cuánto le falta para la zona verde y si lleva carga. Ese último indicador es lo que permite que una sola red haga las dos fases, recoger y entregar, sin ensamblar dos agentes.

## 11 · Qué premiamos: entregar rápido y sin chocar (0:15)

> La recompensa base es sencilla: más diez por completar la tarea, castigo por chocar o por soltar fuera de la zona, y un pequeño coste por cada paso para que vaya rápido.

## 12 · La misma pista que en la sesión 1, ahora en dos fases (0:25)

> Por eso reutilizamos la idea de la sesión 1. Φ estima lo que espero ganar desde cada punto. Sin carga, me guía hacia el objeto que mejor me deja para entregar; con carga, hacia la zona verde. Lo expresamos en la misma escala que la recompensa, como un retorno esperado, y al sumarse en todo el episodio no cambia cuál es la mejor política.

## 13 · El algoritmo: DQN, Q-learning con una red neuronal (0:35)

> Como el estado es continuo, la tabla se convierte en una red neuronal que recibe las variables y da un valor Q por acción. Es Q-learning: el mismo error de antes, pero ajustando pesos. Le añadimos tres ideas de clase: una memoria de experiencias de la que aprende por lotes, una copia de la red que cambia despacio para que el objetivo no se mueva, y en lugar de mirar un paso adelante mira tres.

## 14 · Hiperparámetros: misma red, distinto ritmo por nivel (0:15)

> Mismo algoritmo y misma red en los tres niveles. Cambian la duración, que crece con la dificultad, la exploración inicial y el learning rate, que en el nivel 3 bajamos a la mitad. Ahora veréis por qué.

## 15 · Nivel 1: solo cambiar la recompensa, del 31 % al 84 % (0:20)

> Empezamos con DQN de manual y la recompensa base: 31 % de éxito. Cambiando solo la recompensa, sin tocar nada más, 84 %. Y ajustando DQN, con retornos de tres pasos y menos exploración, 100 %.

## 16 · Nivel 2: el premio está demasiado lejos (0:30)

> El nivel 2 fue el difícil. Con la recompensa base, 0 %: para cobrar hay que coger, llevar y soltar, y eso por azar no pasa nunca. En la gráfica se ven las curvas planas en cero. Con la pista de distancia, una semilla llegó al 37 % y otra al 99 %: misma configuración, distinto resultado. Lo que funcionó fue la pista en escala de valor y explorar menos: 96 % en las dos semillas.

## 17 · Nivel 3: reutilizar el nivel 2, como un fine-tuning (0:25)

> El nivel 3 es la misma tarea con objetos que se mueven. En lugar de empezar de cero, partimos de la red del nivel 2: es un fine-tuning. Y pasa lo mismo que en deep learning: con el mismo learning rate el agente olvida lo aprendido y no gana nada; con la mitad sube al 98,8 %.

## 18 · Mirar los fallos uno a uno: le cuestan las fronteras (0:25)

> Después analizamos los fallos uno a uno. Por ejemplo este: suelta el objeto a menos de un centímetro de la zona. O se queda dando vueltas junto a un objeto que ya podía coger. La hipótesis fue que a la red le cuestan esas fronteras, así que le dimos dos señales directas: puedo coger y estoy en la zona. Mejoró los niveles 1 y 3. En el 2 no superó al original, y por la regla que fijamos antes, nos quedamos con el original.

## 19 · Así aprendieron los modelos finales: éxito y choques (0:25 (recortable))

> Estas son las curvas de entrenamiento de los tres modelos finales. En azul, el éxito durante el entrenamiento, que incluye la exploración; en rojo, los choques, que caen casi a cero; los puntos son la validación sin exploración. Fijaos en el nivel 3: como parte del modelo del nivel 2, arranca ya con un 22 % de éxito frente al 5 % del nivel 2 desde cero. La línea discontinua marca el checkpoint que elegimos.

## 20 · Recompensa y duración durante el entrenamiento (0:20 (recortable))

> La recompensa media por episodio sube y la duración baja hasta estabilizarse cerca de la del camino más corto: unos 13 pasos en el nivel 1 y 39 en los niveles 2 y 3. La recompensa incluye el shaping, por eso no se compara entre niveles.

## 21 · Resultado final: 1.000 escenarios nuevos por nivel (0:25)

> Para el resultado final congelamos los modelos y los probamos en 1.000 escenarios nuevos por nivel. 99, 97 y 99 % de éxito, y cero choques en los tres mil episodios. Aquí lo veis en el nivel 3: va a por el objeto, lo coge y cambia de comportamiento al llevar carga.

## 22 · Vídeos: un éxito y un fallo por nivel (0:20)

> Arriba, un éxito por nivel: en el 2 y el 3 se ve cómo cambia el comportamiento al llevar carga. Abajo, los fallos que quedan: bucles que se repiten hasta el límite de pasos y una suelta justo en el borde de la zona.

## 23 · Rápido y cerca del camino más corto (0:20)

> En detalle: los episodios de éxito duran casi lo mismo que el camino más corto posible, que calculamos con una búsqueda en anchura. Los fallos que quedan son pocos bloqueos y, en el nivel 2, sueltas en el borde. La recompensa media sale negativa precisamente por esos bloqueos, que acumulan 20.000 pasos.

## 24 · Dificultades que nos encontramos (0:25)

> Las principales dificultades: en el nivel 2 el premio está tan lejos que con la recompensa base no se aprende nada. La variación entre semillas: la misma configuración daba 37 o 99 %. En la sesión 1, Q-learning divergía. Tuvimos un error de reproducibilidad al transferir del nivel 1 al 2, que nos obligó a descartar esas corridas. Y quedan bucles y fronteras finas que la red no termina de resolver.

## 25 · Conclusiones: lo que nos llevamos (0:30)

> Tres lecciones. La primera, que la recompensa es la palanca principal: en las dos sesiones fue lo que más cambió el resultado. La segunda, que una semilla no es un resultado. La tercera, que reutilizar un modelo funciona si lo ajustas con cuidado, como en fine-tuning. Como mejoras: evitar los bucles, más semillas y probar variantes de DQN. Gracias.

## 26 · Anexo A · Nivel 3, original frente a elegido (anexo)

> Solo para preguntas. Éxito 974 → 988, truncamientos 25 → 12, trayectorias óptimas 342 → 517.

## 27 · Anexo B · Sesión 1, frontera de Pareto (anexo)

> Solo para preguntas. Configuraciones que ninguna otra supera a la vez en llegadas y pasos extra; empate = a menos de 2 errores estándar; entre empatadas, la de menos pasos extra.
