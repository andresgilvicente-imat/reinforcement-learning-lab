# Cuaderno de laboratorio · Práctica 3 (almacén)

Aprendizaje por Refuerzo · ICAI · curso 2026/2027

Este cuaderno recoge en orden cronológico **todo** lo que hicimos en las dos sesiones: diseños, experimentos que funcionaron y experimentos que no. Cada cifra sale de los ficheros del repositorio; la ruta está indicada en cada entrada. Si falta un dato, aparece como **[FALTA DATO]**.

Convenciones:

- *Llegadas / éxitos*: episodios que terminan en la meta (sesión 1) o con la tarea completada (sesión 2).
- *Pasos extra / exceso*: pasos del agente menos el mínimo posible, calculado con una búsqueda en anchura (BFS) sobre el simulador. Solo se mide en los éxitos.
- *Validación, selección y test*: tres conjuntos de posiciones iniciales distintos. Validación sirve para seguir el aprendizaje, selección para elegir configuración y test se usa una sola vez al final.

---

## Resumen cronológico

| Fecha (git) | Hito |
|---|---|
| 2026-11-01/03 | Material de la práctica; implementación de `valores_q`, `epsilon_greedy`, episodios Sarsa y Q-learning |
| 2026-11-08 | Primera recompensa y programas de ε → **baseline sesión 1** |
| 2026-11-09 | Barridos e1–e6, ajuste de ε (0,2 → 0,001), *reward shaping*, selección por Pareto, agentes de entrega |
| 2026-11-16 | **Baseline sesión 2** (DQN) |
| 2026-11-16 → 27 | Primera ronda (22 corridas, niveles 1→2→3), test 4242, diagnóstico de fallos, segunda ronda (6 corridas), test final de 1.000 episodios |

### Sesión 1 en una línea por paso

BASELINE (Sarsa / Q-learning lineales con tile coding, recompensa +100/−100/−1, ε 0,7 → 0,02) → Sarsa 997,7/1000 llegadas, Q-learning 990,3/1000 y **30 de 180 corridas de Q-learning divergen** (e1) → detectamos que sobraba exploración y que Q-learning es inestable (e2–e3) → bajamos ε a 0,2 → 0,001 → menos pasos extra (Sarsa 0,07) → detectamos que los fallos estaban en el pasillo estrecho y que las teselas finas no ayudaban con la recompensa base (e4) → añadimos *shaping* por potencial (e5) y luego teselas no cuadradas (e6) → **test: 1000/1000 en ambos algoritmos, 0,009 y 0,028 pasos extra**.

### Sesión 2 en una línea por paso

BASELINE (DQN, recompensa base, ε 1,0 → 0,03, n=1) → 31,2 % de éxito en el nivel 1 → shaping: 84,4 % → ajuste de DQN (retornos de 3 pasos, ε inicial 0,5…) → 100 % en validación → nivel 2 con recompensa base: **0 %** (premio demasiado escaso) → shaping que imita el retorno + ε inicial 0,22 → 96,3 % → nivel 3 transfiriendo la red del nivel 2 con *learning rate* menor → 98,75 % → test 4242: 99,2 / 97,7 / 98,4 % → diagnóstico de fallos en fronteras → indicadores binarios (segunda ronda) → **test final 1.000: 99,2 / 97,1 / 98,8 %, cero choques**.

---

# SESIÓN 1 · Llegar a la zona objetivo (aproximación lineal)

**MDP.** Estado: posición continua (x, y) del agente. Acciones: 4 movimientos de 0,25 m. Terminales: llegada a la zona objetivo o choque. Evaluación con un máximo de 200 pasos. Dos clasificaciones: número de llegadas sobre 1000 posiciones y pasos extra.

**Representación.** Tile coding: `TileCoder((n, n), tilings)` con agente lineal. Para comparar diseños con distinto número de capas (tilings) barrimos el paso efectivo **ρ = α · num_tilings**.

**Fijo en toda la sesión.** 2.000 episodios de entrenamiento, γ = 0,99.

**Protocolo anti-sobreajuste** (`experiments/README.md`): validación 100 posiciones (semilla 2627, solo para mirar), selección 1000 posiciones (semilla 777) con 3–5 semillas de entrenamiento por configuración, test 1000 posiciones (semilla 4242) solo para los agentes finales.

Datos: `src/sesion_1/experiments/resultados/e*_*.csv`, `final_test_v*.csv`.

---

### S1-E0 · Baseline: implementación y primera recompensa

- **Objetivo:** tener Sarsa y Q-learning funcionando de punta a punta.
- **Cambio:** implementación de `valores_q`, `epsilon_greedy`, `episodio_sarsa`, `episodio_q_learning`, `recompensa` (commits `91cdd26`, `8914305`).
- **Recompensa:** +100 al llegar, −100 al chocar, −1 por paso.
- **Hiperparámetros:** ε de 0,7 a 0,02 (programa en el código en ese momento).
- **Resultado:** el agente aprende; una ejecución de comprobación dio 95/100 llegadas y 25,47 pasos de media en validación (README §2). Configuración concreta de esa comprobación: [FALTA DATO].
- **Conclusión:** funciona, pero no sabemos qué tesela/α usar. Hace falta un barrido sistemático.

### S1-E1 · Barrido grueso de tile coding y paso

- **Objetivo:** encontrar la zona buena de ρ × teselas × capas.
- **Cambio:** ninguno en el código; `barrido.py` entrena muchas configuraciones en paralelo.
- **Hiperparámetros:** ρ ∈ {0,08; 0,16; 0,24; 0,4} (Sarsa), teselas 6–16, capas {4, 8, 16}, 3 semillas; 60 configuraciones × 3 = 180 corridas por algoritmo.
- **Resultado:**

| Algoritmo | Mejor config. | Llegadas (media 3 semillas) | Pasos extra | Divergencias |
|---|---|---:|---:|---:|
| Sarsa | ρ 0,4 · 10×10 · 4 capas | 997,7 | 0,67 | 0 / 180 |
| Q-learning | ρ 0,04 · 6×6 · 4 capas | 990,3 | 0,89 | **30 / 180** |

- **Conclusión (fallo detectado):** Q-learning necesita un paso unas 10 veces menor y **diverge** con teselas gruesas o pasos grandes (pesos que explotan). Es la "tríada mortal": aproximación de funciones + bootstrap + aprendizaje off-policy. Las teselas gruesas aprenden rápido; las finas dan caminos más precisos pero no les da tiempo en 2.000 episodios.

### S1-E2 · Programas de exploración ε

- **Objetivo:** ver si la exploración por defecto (0,7 → 0,02) era excesiva.
- **Cambio:** 5 programas de ε sobre los 6 mejores diseños de e1, forma `(inicial, final, f1, f2)`: meseta hasta f1·N, decaimiento hasta f2·N.
- **Hiperparámetros:** 5 semillas; 150 corridas por algoritmo.
- **Resultado:** Sarsa mejor con ε bajo (0,3 → 0,001): 997,2 llegadas, 0,51 extra. Q-learning: **21 / 150 divergencias**, más cuanto más explora.
- **Conclusión:** menos exploración es mejor para los dos. En Q-learning, explorar más separa la política que actúa de la que aprende (greedy) y agrava la divergencia.

### S1-E3 · Aún menos exploración

- **Objetivo:** confirmar la tendencia de e2.
- **Cambio:** 4 programas de ε bajo sobre los 4 mejores diseños; 80 corridas por algoritmo.
- **Resultado:** Sarsa ρ 0,24 · 12×12 · 4 con ε 0,2 → 0,001 (meseta 5 %, decae hasta 60 %): 997,2 llegadas y **0,069 pasos extra** (antes 0,53). Q-learning 6×6 · 4: 989,0 llegadas, 0,167 extra, 0 divergencias.
- **Conclusión:** con ε → 0 Sarsa deja de guardar "margen de seguridad" frente a las paredes y hace caminos más cortos. Fijamos ε = 0,2 → 0,001 [0,05; 0,6] en el código (commit `b97f64d`).
- **Primeros campeones (test, recompensa base, `final_test_v1_base.csv`):** Sarsa α 0,06 · 12×12 · 4 · semilla 2 → **998/1000, 2 choques, 0,051 extra**. Q-learning α 0,01 · 6×6 · 4 · semilla 2 → **999/1000, 1 choque, 0,153 extra**.
- **Fallos restantes:** todos con inicio en y ≈ 0,6–0,8, el pasillo de 0,6 m bajo los obstáculos, que una tesela de 0,83 m no distingue.

### S1-E4 · Teselas no cuadradas con recompensa base (FALLIDO)

- **Objetivo:** dar más resolución en y, donde está el pasillo.
- **Cambio:** teselas 10×16 … 16×20.
- **Resultado:** Sarsa 12×20: 999,0 llegadas pero **0,80 pasos extra** (empeora). Q-learning: máximo 975,4 llegadas (peor que 6×6).
- **Conclusión:** más resolución sin una señal de aprendizaje mejor no ayuda: hay más pesos que aprender con la misma información escasa (solo −1 por paso y el premio al final).

### S1-E5 · Reward shaping por potencial

- **Objetivo:** dar una señal densa que indique si cada paso acerca o aleja de la meta.
- **Cambio:** `r' = r + γ·Φ(s') − Φ(s)`, con Φ(s) = −(distancia geodésica a la meta en pasos), calculada con un BFS sobre una rejilla de 5 cm; Φ(terminal) = 0 (commit `2659614`).
- **Resultado:** Q-learning ρ 0,06 · 12×12 · 4: **999,0 llegadas, 0,067 extra, 0 divergencias** (antes 989–990 y obligado a 6×6). Sarsa 998,8 (dentro del ruido).
- **Conclusión:** el shaping no cambia la política óptima (Ng, Harada y Russell, 1999) pero hace la señal densa: un paso que acerca recibe ≈ 0 y uno que aleja ≈ −2. Elimina la divergencia de Q-learning porque los objetivos ya no dependen de largas cadenas de `max`.

### S1-E6 · Shaping + teselas finas no cuadradas

- **Objetivo:** comprobar si, ahora que la señal es densa, la resolución fina sí ayuda.
- **Resultado:** Sarsa ρ 0,16 · 12×20 · 4: **999,4 llegadas, 0,023 extra**. Q-learning ρ 0,08 · 12×16 · 8: **999,4, 0,060 extra**. 0 divergencias.
- **Conclusión:** el shaping es lo que desbloquea la resolución fina. Las teselas no cuadradas igualan las llegadas con caminos más precisos y menos pesos.

### S1-E7 · Elección final (frontera de Pareto) y test

- **Objetivo:** elegir un agente por algoritmo sin sobreajustar al conjunto de selección.
- **Cambio:** `elige.py`: descarta configuraciones con divergencias o con alguna semilla < 500 llegadas, construye la frontera de Pareto (llegadas vs pasos extra), considera empatadas las que están a menos de 2 errores estándar de la mejor y entre ellas elige la de menos pasos extra. Después elige semilla con la misma regla.
- **Resultado en test (1000 posiciones nunca vistas, `final_test_v2_shaping.csv`):**

| Agente | α | Teselas × capas | Semilla | Llegadas | Choques | Pasos extra | Pasos de entrenamiento |
|---|---:|---|---:|---:|---:|---:|---:|
| Sarsa | 0,04 | 12×20 × 4 | 1 | **1000** | 0 | **0,009** | 46.315 |
| Q-learning | 0,01 | 12×16 × 8 | 2 | **1000** | 0 | **0,028** | 46.785 |

- **Gráfica:** `resultados/curvas.png`. Con shaping el agente llega casi al 100 % en ~150 episodios; con la recompensa base tarda ~1.200. Además consume menos experiencia: ~47 mil pasos frente a 65 mil (Sarsa base) y 81 mil (Q-learning base).
- **Recompensa media en entrenamiento:** [FALTA DATO] (no se guardó en los CSV de la sesión 1).
- **Conclusión de la sesión 1:** el diseño de la **recompensa** fue el cambio que más aportó; los hiperparámetros solo afinaron.

---

# SESIÓN 2 · Almacén con DQN (aproximación no lineal)

**Por qué cambiamos de método.** El tile coding solo no basta (pautas): con tres objetos, una fase de carga y objetos que se mueven, el número de combinaciones explota. Usamos **DQN** de Stable-Baselines3: una red neuronal que recibe variables diseñadas por nosotros y devuelve un valor Q por acción.

**MDP común.**

| | Nivel 1 | Niveles 2 y 3 |
|---|---|---|
| Acciones | ↑ ↓ ← → y coger (5) | las 5 + soltar (6) |
| Éxito terminal | primera recogida | soltar con carga dentro de la zona verde |
| Fallo terminal | choque | choque o soltar con carga fuera de la zona |
| Truncamiento | 20.000 pasos | 20.000 pasos |
| Objetos | 3 fijos | fijos (N2) / posición aleatoria (N3) |

**Representación (ingeniería de variables, "geométrica").** Posición normalizada del agente; por objeto, desplazamiento en x e y y margen hasta el radio de recogida (0,8 m); cuatro holguras con signo (cuánto espacio libre queda en el destino de cada movimiento). En entrega: indicador de carga y dos márgenes respecto a la zona verde. **15 entradas (N1), 18 (N2–N3).** La versión "compacta" quita las holguras (11 / 14).

**Recompensa base (`almacen-v1`).** +10 éxito, −12 choque, −14 entrega fallida, −0,08 por movimiento, −0,35 por acción sin efecto (coger fuera de alcance, soltar sin carga). En N2–N3 coger no da premio: el premio llega al entregar.

**Shaping.** `r' = r + γ·Φ(s') − Φ(s)`, Φ = 0 en terminales reales y conservado al truncar.
- *Shaping "distancia" (lineal):* Φ ≈ −distancia Manhattan pendiente con desvío por los pasillos.
- *Shaping "valor":* convierte la distancia pendiente d (en pasos) en el retorno esperado: `Φ(s) = 10·γ^d − 0,08·(1 − γ^d)/(1 − γ)`.

**Constantes de DQN (todas las corridas).** Red 128 × 128 (MLP), γ = 0,99, buffer 100.000, lote 64, 1.000 pasos antes de aprender, ε final 0,03, fracción de exploración 0,65, CPU.

**Protocolo.** Validación periódica (banco 2627 → elegir checkpoint), selección (banco 9113, 160 episodios, corte auxiliar 256 pasos → elegir configuración), test (banco 4242, 384 episodios, límite oficial 20.000 pasos).

Datos: `src/sesion_2/experiments/resultados/entorno_N/<corrida>/` (`configuracion.json`, `mejor_validacion.json`, `resumen_entrenamiento.json`), `entorno_N/seleccion/`, `entorno_N/test_definitivo/`.

## Primera ronda (22 corridas)

### S2-E1a · Baseline nivel 1: DQN con recompensa base

- **Objetivo:** punto de partida con DQN "de manual".
- **Cambio:** ninguno respecto a la recompensa base.
- **Hiperparámetros:** lr 5·10⁻⁴, ε 1,0 → 0,03 lineal, n = 1 paso, actualizar cada 4 pasos, red objetivo cada 750, **120.000 interacciones**, semilla 42.
- **Resultado:** mejor checkpoint **31,2 % de éxito** en validación, 0 choques, 13,3 pasos en los éxitos, retorno medio −12,3. 2.438 episodios.
- **Conclusión:** como en la sesión 1, el premio está lejos y la señal es escasa.

### S2-E1b · Nivel 1 con shaping (misma semilla y mismos hiperparámetros)

- **Cambio:** solo la recompensa (shaping de distancia).
- **Resultado:** **84,4 %** de éxito en validación, 15,8 pasos, retorno 3,0. 3.728 episodios (episodios más cortos = más experiencia útil).
- **Conclusión:** la lección de la sesión 1 se repite con red neuronal. Comparación limpia: solo cambió la recompensa.

### S2-E1c · Nivel 1, ajuste de DQN: retornos de 3 pasos, ε lineal vs tres fases

- **Objetivo:** pasar del 84 % al 100 % y comparar dos formas de bajar ε.
- **Cambio (varios a la vez):** n = 3 pasos, lr 4·10⁻⁴, ε inicial 0,5, actualizar cada 2 pasos, red objetivo cada 500, **240.000 interacciones**; programa ε lineal o de tres fases (meseta 5 % + decaimiento exponencial + residual). 2 semillas (42, 17).
- **Resultado (selección 160 episodios):** las dos 100 % de éxito y 0 choques; lineal **13,23 pasos**, tres fases 13,94.
- **Conclusión:** se elige **lineal semilla 42** (empate en éxito, desempate por duración). ⚠️ Cambiamos cinco cosas a la vez, así que no sabemos cuál aportó más: [ablación no realizada].

### S2-E1d · Nivel 1, representación compacta

- **Objetivo:** ¿hacen falta las holguras?
- **Cambio:** representación compacta (sin holguras), 1 semilla, resto igual a E1c.
- **Resultado:** 100 % en validación, 14,80 pasos. Resultado en selección: [FALTA DATO] (no entró en la tabla de selección).
- **Conclusión:** no mejora a la geométrica; mantenemos la geométrica, que además generaliza mejor a los niveles con estanterías entre agente y objeto.

### S2-E2a · Baseline nivel 2: recompensa base (FALLIDO)

- **Hiperparámetros:** los de E1c, 320.000 interacciones, semilla 42.
- **Resultado:** **0 % de éxito**, retorno −20,5. Solo 777 episodios en 320.000 pasos (≈ 412 pasos por episodio): el agente vaga sin encontrar la entrega.
- **Conclusión:** encadenar coger + transportar + soltar por azar es casi imposible. Problema de **exploración con recompensa escasa**.

### S2-E2b · Nivel 2 con shaping de distancia (inestable)

- **Resultado (selección):** semilla 42 → **37,5 %**, semilla 17 → **99,4 %** (media 68,4 % ± 30,9).
- **Conclusión:** funciona solo con algunas semillas. Una sola semilla nos habría engañado en cualquier dirección.

### S2-E2c · Nivel 2 con retornos de 5 pasos (FALLIDO)

- **Cambio:** n = 5 en lugar de 3.
- **Resultado:** **0 %** en las dos semillas; solo ~420 episodios en 320.000 pasos.
- **Conclusión:** mirar más pasos adelante añade varianza y no ayudó aquí; nos quedamos con n = 3.

### S2-E2d · Nivel 2 con shaping de valor y ε inicial 0,22

- **Cambio:** potencial "valor" (la distancia convertida a retorno esperado, en la misma escala que el premio) y ε inicial 0,22 en lugar de 0,5.
- **Resultado (selección):** semilla 42 → **97,5 %** (38,1 pasos, 1,9 % entregas fallidas), semilla 17 → 95,0 % (59,3 pasos). Media **96,25 %**, 0 choques.
- **Conclusión:** se elige **valor-n3 semilla 42**. Cambiaron dos cosas a la vez (potencial y ε), así que el resultado respalda la combinación, no cada factor por separado.

### S2-E2e · Transferencia nivel 1 → nivel 2 (DESCARTADO por error)

- **Cambio:** partir de la red del nivel 1, añadiendo a cero los pesos de las entradas nuevas y una salida nueva para "soltar".
- **Resultado:** 96,9 % y 100 % en validación, pero **quedó fuera de la selección**: al cargar el modelo de origen después de crear el destino, SB3 volvía a fijar la semilla global y las corridas no eran comparables.
- **Conclusión:** error de reproducibilidad corregido (se carga primero el origen). El modelo final del nivel 2 se entrenó desde cero.

### S2-E3 · Nivel 3: desde cero vs transferencia desde nivel 2

- **Objetivo:** el nivel 3 es la misma tarea con objetos que cambian de sitio; aprovechar lo aprendido en el nivel 2.
- **Cambio:** tres variantes, 2 semillas cada una, 400.000 interacciones, shaping de valor, ε 0,22 → 0,03:
  1. desde cero, lr 4·10⁻⁴;
  2. transferencia de los pesos del nivel 2 (optimizador y memoria nuevos), lr 4·10⁻⁴;
  3. transferencia con **lr 2·10⁻⁴**.
- **Resultado (selección):**

| Variante | Éxito medio | Pasos en éxitos |
|---|---:|---:|
| Desde cero | 94,06 % | 40,4 |
| Transferencia, mismo lr | 93,13 % | 38,5 |
| **Transferencia, lr mitad** | **98,75 %** | 39,2 |

- **Conclusión:** transferir solo ayuda si el *learning rate* es pequeño; con el mismo lr la red "olvida" lo aprendido al principio. Es la misma idea que el *fine-tuning*. Se elige la semilla 17 (empate a 98,75 %, menos pasos).

### S2-T1 · Test independiente (banco 4242, 384 episodios, límite 20.000)

| Nivel | Modelo | Éxitos | Choques | Entregas fallidas | Truncamientos | Pasos en éxitos (media ± DE) | Retorno medio |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | shaping-n3-lineal s42 | 381/384 (99,2 %) | 0 | — | 3 | 13,77 ± 7,82 | −1,12 |
| 2 | valor-n3-lineal s42 | 375/384 (97,7 %) | 0 | 6 | 3 | 38,91 ± 7,58 | −32,68 |
| 3 | transfer-valor-n3-lr2 s17 | 378/384 (98,4 %) | 0 | 0 | 6 | 38,26 ± 8,90 | −97,75 |

Nota: el retorno medio es muy negativo porque un solo truncamiento son 20.000 pasos de penalización. Para comparar usamos tasas y pasos.

### S2-D1 · Diagnóstico de los 18 fallos del test 4242

- **Herramienta:** `diagnostico.py` reproduce cada fallo paso a paso guardando posiciones, entradas de la red y todos los Q; detecta estados repetidos (ciclos). `eficiencia.py` compara con el BFS.
- **Resultado:**
  - N1: 3 ciclos verticales **justo al lado de una posición válida de recogida** (a 1–2 acciones).
  - N2: 6 sueltas entre 8,991 y 8,9996 m, **a menos de 1 cm de la zona** (bastaba un paso arriba); 2 ciclos y 1 suelta repetida sin carga.
  - N3: 6 bloqueos antes de recoger (2 ciclos, 3 "coger" fuera de alcance repetido, 1 soltar sin carga).
  - Exceso medio de pasos: 1,23 / 1,42 / 3,65; óptimas entre los éxitos: 177/381, 152/375, 135/378.
- **Hipótesis:** a la red le cuestan las **fronteras** donde una diferencia mínima de posición cambia el resultado de una acción ("¿estoy dentro del alcance?", "¿estoy dentro de la zona?").

## Segunda ronda · "cierre-v2" (6 corridas)

**Protocolo fijado antes de entrenar** (`protocolo_cierre.json`): validación 96 episodios, selección 512, test nuevo de 1.000 por nivel (raíz 19034242). Orden de criterios: éxito > choques > entregas fallidas > exceso de pasos. Regla de sustitución: la media de las 2 semillas **y** la mejor semilla deben superar al original; en empate se queda el original. Modelos congelados con hash SHA-256 antes de generar el banco de test.

### S2-E4 · Indicadores binarios (representación "geométrica-binaria")

- **Objetivo:** atacar los fallos de frontera.
- **Cambio:** se añade 1 bit "puedo coger ahora" (N1: 15 → 16 entradas) y en N2–N3 además 1 bit "estoy dentro de la zona de entrega" (18 → 20). En N3 se transfiere el modelo original del nivel 2 poniendo **a cero los pesos de las columnas nuevas**: al inicio la red se comporta exactamente como la del nivel 2.
- **Hiperparámetros:** iguales a los originales (N1: 240k, ε₀ 0,5, lr 4·10⁻⁴; N2: 320k, ε₀ 0,22, lr 4·10⁻⁴; N3: 400k, ε₀ 0,22, lr 2·10⁻⁴); semillas 42 y 17. Total 1.920.000 interacciones nuevas; ~2–3,5 min por corrida en CPU.
- **Resultado (selección, 512 episodios):**

| Nivel | Original | Binaria s42 | Binaria s17 | Decisión |
|---|---:|---:|---:|---|
| 1 | 506 | 509 | 509 | **Binaria s17** (menor exceso: 0,41 vs 0,48 pasos) |
| 2 | 499 | 480 (4 choques) | 510 (1 choque) | **Original** (media candidata 495 < 499) |
| 3 | 500 | 508 | 502 | **Binaria s42** |

- **Conclusión:** el bit ayuda claramente en N1 y N3. En N2 eliminó las entregas fallidas, pero introdujo choques y mucha variación entre semillas; la regla registrada de antemano obliga a mantener el original. No cambiamos la regla a posteriori.

### S2-T2 · Test final (1.000 escenarios nuevos por nivel, límite 20.000)

| Nivel · modelo | Éxitos | IC 95 % (Wilson) | Choques | Entregas fallidas | Truncam. | Pasos BFS / DQN en éxitos | Exceso medio | Eficiencia global | Retorno medio |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 original | 987 | 97,8–99,2 % | 0 | — | 13 | 12,66 / 13,98 | 1,32 | 88,4 % | −8,02 |
| **1 binaria s17** | **992** | 98,4–99,6 % | 0 | — | 8 | 12,49 / 12,86 | **0,36** | **96,7 %** | −7,52 |
| **2 original s42** | **971** | 95,9–98,0 % | 0 | 18 | 11 | 37,45 / 38,88 | 1,43 | 93,7 % | −65,24 |
| 3 original | 974 | 96,2–98,2 % | 0 | 1 | 25 | 35,35 / 39,33 | 3,98 | 88,6 % | −162,93 |
| **3 binaria s42** | **988** | 97,9–99,3 % | 0 | 0 | 12 | 35,37 / 38,89 | **3,52** | **90,9 %** | −49,23 |

- Trayectorias óptimas: N1 428 → **808**; N3 342 → **517**; N2 431.
- Cero choques en los 3 niveles: con 1.000 episodios, la tasa real de choque es como mucho ≈ 0,38 % (Wilson 95 %).
- Duración media global (incluye truncamientos de 20.000 pasos): 172,8 / 258,4 / 278,4 pasos. En los éxitos: 12,9 / 38,9 / 38,9.
- **Fallos que quedan:** N1: 6 ciclos de movimiento + 2 "coger" fuera de alcance repetido. N2: 18 sueltas fuera de zona + 11 bloqueos. N3: 9 ciclos + 2 coger fuera de alcance + 1 soltar sin carga.
- **Vídeos:** `cierre-v2/entorno_N/test/grabaciones/episodio_01_*.gif` (éxito) y `episodio_02_*.gif` (fallo).

## Modelos definitivos

| | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---|---|---|
| Representación | geométrica + 1 bit (16) | geométrica (18) | geométrica + 2 bits (20) |
| Recompensa | base + shaping distancia | base + shaping valor | base + shaping valor |
| Inicio | desde cero | desde cero | pesos del nivel 2 (columnas nuevas a cero) |
| lr | 4·10⁻⁴ | 4·10⁻⁴ | 2·10⁻⁴ |
| ε | 0,50 → 0,03 | 0,22 → 0,03 | 0,22 → 0,03 |
| n pasos / γ | 3 / 0,99 | 3 / 0,99 | 3 / 0,99 |
| Checkpoint elegido / presupuesto | 180k / 240k | 320k / 320k | 360k / 400k (+320k previos en N2) |
| Semilla | 17 | 42 | 42 |

Comunes: MLP 128 × 128, buffer 100.000, lote 64, aprender cada 2 pasos, red objetivo cada 500, 1.000 pasos de calentamiento.

**Métricas de entrenamiento de los modelos definitivos** (`entrenamiento.csv`; con exploración ε y recompensa con shaping):

| Nivel | Episodios | Éxito / choque, primer 10 % | Éxito / choque, último 20 % | Recompensa media, último 20 % | Duración media, último 20 % |
|---|---:|---:|---:|---:|---:|
| 1 (binaria s17) | 14.872 | 65,8 % / 34,2 % | 99,0 % / 1,0 % | 11,24 | 13,3 pasos |
| 2 (original s42) | 6.721 | 5,1 % / 48,0 % | 82,1 % / 4,0 % | −4,62 | 38,9 pasos |
| 3 (binaria s42, desde N2) | 9.129 | 21,5 % / 39,4 % | 85,9 % / 4,4 % | −4,04 | 39,0 pasos |

El nivel 3 arranca con un 21,5 % de éxito gracias a los pesos del nivel 2, frente al 5,1 % del nivel 2 entrenado desde cero. Curvas: `docs/slides/fig/curvas_exito.png` y `curvas_ret_pasos.png`.

## Lo que aprendimos

1. **La recompensa es la palanca principal** (sesión 1: Q-learning deja de diverger; sesión 2: nivel 1 del 31 % al 84 %, nivel 2 del 0 % al 96 %).
2. **Una semilla no es un resultado** (nivel 2 con shaping de distancia: 37,5 % vs 99,4 % según la semilla).
3. **Transferir necesita un lr pequeño** (93,1 % → 98,75 %).
4. **Mirar los fallos uno a uno** da hipótesis concretas (fronteras → bits binarios).
5. **Separar selección y test** y fijar la regla de antemano evita engañarse (por eso en N2 se quedó el original).

## Pendiente / posibles mejoras

- Ablación de los cambios que hicimos juntos (E1c y E2d).
- Más semillas por configuración en la sesión 2 (solo 2).
- Romper ciclos: limitar repeticiones de acciones sin efecto o penalizar estados repetidos.
- Entregas a < 1 cm del borde: margen de seguridad en la recompensa de soltar.
- Probar *Double DQN* o *Dueling DQN*; probar a transferir N1 → N2 ya con el error de semilla corregido.
- Recompensa media de entrenamiento de la sesión 1: [FALTA DATO].
