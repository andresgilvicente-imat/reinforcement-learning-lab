# Preguntas probables (⚠️) · Proyecto final RL

La estructura de la presentación, los tiempos y el guion hablado están en [guion_presentacion.md](guion_presentacion.md), y también en las notas del orador de `presentacion.pptx`. Aquí quedan las respuestas cortas preparadas para el turno de preguntas individual.

⚠️ **PREGUNTA PROBABLE: ¿qué es el tile coding?**
> Dividimos el plano en una rejilla de casillas (teselas) y superponemos varias rejillas desplazadas. Cada posición activa una casilla por rejilla, y el valor Q es la suma de los pesos de las casillas activas. Es una aproximación lineal: posiciones cercanas comparten casillas y por tanto comparten lo aprendido.

⚠️ **PREGUNTA PROBABLE: ¿por qué divergía Q-learning y Sarsa no?**
> Es la "tríada mortal": aproximación de funciones + bootstrap + aprendizaje off-policy. Q-learning aprende la política greedy mientras actúa con otra (ε-greedy), y el `max` propaga errores de estimación. Sarsa es on-policy y es más estable. Al bajar la exploración y añadir shaping, desaparecieron las divergencias.

⚠️ **PREGUNTA PROBABLE: ¿cómo elegisteis los hiperparámetros? (barrido / Pareto)**
> Hicimos barridos: entrenar muchas combinaciones (tamaño de tesela, número de rejillas, paso, ε) con 3–5 semillas cada una y evaluarlas en 1.000 posiciones distintas de las de test. Como había dos clasificaciones (llegadas y pasos extra), nos quedamos con las configuraciones que ninguna otra supera en las dos cosas a la vez: eso es la frontera de Pareto. Entre las empatadas en llegadas elegimos la de menos pasos extra.

⚠️ **PREGUNTA PROBABLE: ¿por qué separar selección y test?**
> Si eliges la mejor de muchas configuraciones mirando un conjunto, esa puntuación sale optimista: has elegido en parte la que tuvo suerte. Es el mismo problema que ajustar hiperparámetros sobre el conjunto de test. El test solo se usa con los modelos ya congelados, y por eso es una estimación honesta.

⚠️ **PREGUNTA PROBABLE: ¿por qué el shaping no cambia la política óptima?**
> Porque es una diferencia de potenciales. Al sumar el retorno descontado de un episodio, los términos γΦ(s_{t+1}) − Φ(s_t) se cancelan en cadena y queda solo −Φ(s₀), que es igual para cualquier política desde ese inicio. Todas las políticas se desplazan la misma cantidad, así que el orden entre ellas no cambia (Ng, Harada y Russell, 1999). Por eso ponemos Φ = 0 en los estados terminales.

⚠️ **PREGUNTA PROBABLE: ¿qué diferencia hay entre el shaping de "distancia" y el de "valor"?**
> El de distancia usa Φ = −distancia que falta. El de valor convierte esa distancia en el retorno que esperaríamos si fuéramos directos: `Φ = 10·γ^d − 0,08·(1−γ^d)/(1−γ)`. Así Φ está en la misma escala que los Q que aprende la red, y en el nivel 2 fue lo que funcionó.

⚠️ **PREGUNTA PROBABLE: ¿para qué sirven las holguras?**
> Son el espacio libre que queda si me muevo en cada dirección. La distancia a un objeto no dice nada si hay una estantería en medio; la holgura le dice a la red "por ahí choco".

⚠️ **PREGUNTA PROBABLE: ¿por qué experience replay y red objetivo?**
> Las transiciones consecutivas están muy correlacionadas; muestrear al azar de una memoria rompe esa correlación y reutiliza cada experiencia varias veces. La red objetivo fija el valor `y` durante 500 pasos: si usáramos la misma red que estamos cambiando, perseguiríamos un objetivo que se mueve y el entrenamiento oscila.

⚠️ **PREGUNTA PROBABLE: ¿qué son los retornos de n pasos? ¿Por qué 3 y no 5?**
> Es el punto intermedio entre Monte Carlo y TD(0): sumamos 3 recompensas reales y luego estimamos el resto con la red. Propaga el premio más rápido hacia atrás. Con 5 pasos probamos en el nivel 2 y dio 0 % en las dos semillas: más pasos reales significa más varianza, y además los pasos tomados al azar por ε contaminan más el objetivo. Se parece a las *eligibility traces*, pero con una ventana fija.

⚠️ **PREGUNTA PROBABLE: ¿qué pasa al truncar a 20.000 pasos?**
> Truncar no es un final real: el agente podría seguir. Por eso en el truncamiento seguimos estimando el futuro con la red (bootstrap), y solo cortamos en finales reales (éxito, choque, entrega fallida).

⚠️ **PREGUNTA PROBABLE: ¿por qué bajar ε inicial a 0,22 ayuda?**
> Con 0,5, la mitad de las acciones son aleatorias, y encadenar coger + transportar + soltar con tanto ruido es muy raro. Con el shaping ya tenemos una buena guía, así que conviene seguirla más. Cambiamos ε y el potencial a la vez, así que el resultado respalda la combinación, no cada cosa por separado.

⚠️ **PREGUNTA PROBABLE: ¿qué es la "recompensa media" en vuestras gráficas y por qué es negativa?**
> Es la suma sin descontar de recompensas por episodio. En test, la media sale negativa (por ejemplo −65 en el nivel 2) porque un solo episodio truncado acumula 20.000 pasos de penalización. Por eso comparamos con % de éxito y pasos, y no con la recompensa media, que además cambia de escala al cambiar el shaping.

⚠️ **PREGUNTA PROBABLE: ¿cómo hicisteis exactamente la transferencia?**
> Copiamos los pesos de la red del nivel 2 y creamos de nuevo el optimizador y la memoria de experiencias, porque las experiencias viejas son de otro entorno. Cuando la red nueva tenía entradas extra (los bits), pusimos a cero los pesos de esas entradas: al empezar, la red da exactamente los mismos Q que la del nivel 2 y las entradas nuevas van ganando peso poco a poco.

⚠️ **PREGUNTA PROBABLE: ¿por qué no transferisteis del nivel 1 al 2?**
> Lo probamos (96,9 % y 100 % en validación), pero detectamos un error: al cargar el modelo de origen se reiniciaba la semilla global y las corridas no eran comparables con el resto. Lo corregimos, pero descartamos esos resultados; el nivel 2 final se entrenó desde cero.

⚠️ **PREGUNTA PROBABLE: si la binaria s17 del nivel 2 sacó 510/512, ¿por qué no la elegisteis?**
> Porque la otra semilla sacó 480/512 con choques: la media (495) quedaba por debajo del original (499). Fijamos la regla antes de entrenar: la media y la mejor semilla tenían que superar al original. Elegir la semilla buena a posteriori habría sido quedarnos con la que tuvo suerte.

⚠️ **PREGUNTA PROBABLE: ¿cómo calculáis el camino mínimo (BFS)?**
> Desde la posición inicial de cada escenario exploramos todos los estados alcanzables con 1 acción, luego con 2, etc., usando el mismo simulador (mismas colisiones, mismo alcance). El primer estado que completa la tarea da el mínimo. En entrega cuenta coger y soltar y tiene en cuenta que coger el objeto más cercano puede no ser lo mejor. Solo se usa para evaluar; el agente nunca lo ve.

⚠️ **PREGUNTA PROBABLE: con 0 choques en 1.000, ¿podéis decir que nunca choca?**
> No. Con un intervalo de Wilson del 95 %, la tasa real de choque es como mucho ≈ 0,38 %. Es un resultado de un banco concreto de escenarios.

⚠️ **PREGUNTA PROBABLE: ¿qué es el intervalo de Wilson?**
> Un intervalo de confianza para una proporción que funciona bien cerca de 0 % o 100 %, donde el intervalo normal clásico da valores imposibles (por debajo de 0 o encima de 1).
