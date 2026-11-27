# Sesión 2 · Experimentos del almacén

Ejecuta los comandos desde la raíz del repositorio con el entorno de Python
activado. El código se comprobó con Stable-Baselines3 2.9.2. Cada ejecución
guarda las versiones efectivas. Los resultados quedan en
`final_practice/src/sesion_2/experiments/resultados/`, excluido del control de
versiones para conservar localmente los modelos, los buffers y las grabaciones.

## Modelo de decisión

| Componente | Nivel 1 | Niveles 2 y 3 |
|---|---|---|
| Estado físico | Centro del agente, posiciones de los objetos, identidad del objeto portado y estado terminal | Mismas variables. Al portar un objeto, su posición sigue al agente |
| Acciones | Arriba, abajo, izquierda, derecha y coger | Las cinco anteriores y soltar |
| Inicio | Centro uniforme sobre las posiciones libres, sin carga, tres objetos fijos | La misma distribución de centros. El nivel 2 mantiene los objetos fijos. El nivel 3 sortea sus alturas y su lado dentro de la estantería |
| Éxito terminal | Primera recogida | Suelta con carga dentro de la zona verde |
| Fracaso terminal | Choque contra el perímetro o una estantería | Choque o suelta con carga fuera de la zona verde |

Condicionada al estado y a la acción, la transición física es determinista.
El movimiento cambia el centro en 0,25 m si la nueva posición es libre. El
simulador comprueba la colisión contra rectángulos expandidos por el radio del
agente y termina dejando el centro en su posición anterior. Recoger requiere
una distancia al centro de hasta 0,8 m. Al recoger, el simulador conserva la
identidad del objeto y la acción de recoger pasa a ser improductiva. Soltar
sin carga tampoco produce un cambio. A los 20.000 pasos sin terminar se activa
el truncamiento. El contador forma parte del estado del simulador para ese
límite externo y la DQN sigue estimando la tarea física estacionaria mediante
bootstrap al truncar.

La observación oficial de 11 valores contiene las posiciones en `float32`,
la fase de carga y dos indicadores terminales. La red recibe la posición
absoluta normalizada y, por objeto, los dos desplazamientos relativos y el
margen radial de recogida. Las posiciones absolutas de los objetos se pueden
reconstruir a partir del centro y los desplazamientos, a la precisión de la
observación. En la variante geométrica se añaden cuatro holguras firmadas
hacia las estanterías y el perímetro en los destinos de los movimientos.
Son variables continuas para aprender a evitar colisiones. Las cinco o seis
acciones originales compiten en cada decisión. Para las tareas de entrega,
el vector incluye la fase de carga y dos márgenes firmados del rectángulo
de entrega. La geometría fija es conocida y la red nunca necesita los
indicadores terminales para tomar una decisión. Las entradas tienen 11 o 15
componentes en el nivel 1 y 14 o 18 en la tarea de entrega.

## Recompensa y aprendizaje

La recompensa base es 10 al completar la tarea, −12 por choque, −14 por
entrega fallida, −0,35 por acción sin efecto y −0,08 por movimiento libre.
En la tarea de entrega la recogida paga el coste de un paso. La recogida en
el nivel 1 es un éxito terminal. El descuento y el coste por paso favorecen
los éxitos rápidos entre trayectorias con los mismos tipos de acciones.
La selección empírica prioriza tasa de éxito, duración de los éxitos y
frecuencia de choques, en ese orden.

El shaping usa `r' = r + gamma * Phi(s') - Phi(s)` con el mismo gamma que la
DQN. La versión lineal estima el trabajo pendiente a partir de distancias
Manhattan a rectángulos inscritos en las zonas de recogida, incorporando un
desvío aproximado por los pasillos cuando la línea horizontal atraviesa una
estantería. Con carga, la referencia es el rectángulo de entrega. Antes de
recoger se suma un coste aproximado para transportar el objeto desde cada
candidato. Este escalar solo modifica la recompensa. La política que se ejecuta
durante la evaluación es la salida greedy de la red con las características
de la observación.

La variante `shaping-valor` convierte la distancia estimada en un retorno
aproximado. Si `d` es la distancia dividida por 0,25, `Phi(s) =
10 * gamma**d - 0.08 * (1 - gamma**d) / (1 - gamma)`. El paso de recogida
se añade como un movimiento equivalente cuando queda por recoger y después
se requiere entregar. El último premio de éxito se descuenta tras esos
pasos. Ambas variantes ponen el potencial sucesor a cero en los terminales
reales y lo conservan al truncar. La suma descontada del shaping se reduce
a `-Phi(s0) + gamma**T * Phi(sT)`. El término final se anula al terminar
y en el límite infinito con potencial acotado. En un truncamiento el
bootstrap aporta el término que cancela el potencial restante. En estas
condiciones se conserva el orden de las políticas del MDP de la recompensa
base. Recoger más de una vez es imposible bajo la dinámica oficial y un
ciclo no acumula una ventaja descontada frente a la recompensa base.

DQN aproxima (Q(s,a)) con una MLP. Usa el máximo de la red objetivo
actualizada periódicamente para formar los objetivos TD, un búfer de
experiencia para reutilizar transiciones y una política de comportamiento
epsilon-greedy. El aprendizaje es off-policy. La configuración expone
el número de pasos del backup que ofrece SB3, la frecuencia de entrenamiento,
las actualizaciones por ciclo, las capas y los parámetros de exploración.
El programa lineal lo proporciona SB3. El programa de tres fases aplica
una meseta inicial, un decaimiento exponencial y un valor residual.

## Protocolo de evaluación

- Entrenamiento con un flujo inicializado por la semilla de la corrida.
- Validación periódica en el banco 2627. El corte auxiliar de 256 se registra
  como `corte`. Se utiliza para comparar políticas que todavía están aprendiendo.
- Selección de configuración y semilla en el banco 9113. Se comparan los
  mejores checkpoints de cada corrida según la validación periódica.
- Test final en el banco 4242, con el límite oficial de 20.000 pasos.
  Los bancos generan semillas enteras disjuntas. Las colocaciones iniciales y
  los objetos de cada episodio se guardan con las métricas.
- El retorno medio es la suma sin descuento de los premios recibidos.
  Al comparar recompensas distintas, se usan las tasas de eventos y los pasos.
- En la tarea de entrega los pasos desde la recogida se calculan sobre
  entregas exitosas. Los pasos hasta la recogida se calculan sobre todas las
  partidas que recogieron. La fracción de acciones sin efecto se pondera
  por el número de pasos.

`entrenamiento.csv` registra episodios completados. `validacion.csv` registra
cada evaluación intermedia. `resumen_entrenamiento.json` distingue pasos de
interacción, episodios y actualizaciones de la red. Los checkpoints tienen
el modelo, el optimizador y el replay comprimido. La continuación conserva
los pesos y el replay, inicia un episodio nuevo y programa epsilon sobre el
presupuesto acumulado resultante. Es una continuación reproducible con la
semilla indicada en la nueva configuración, sin restaurar el estado exacto
del episodio previo ni todos los flujos de aleatoriedad del proceso.

## Reproducción de los modelos seleccionados

Desde la raíz del repositorio:

```bash
M=final_practice.src.sesion_2.main
R=final_practice/src/sesion_2/experiments/resultados

python -m "$M" --modo entrenar --entorno 1 --seed 42 --run-id replica-e1 \
  --timesteps 240000 --evalua-cada 30000 --checkpoint-cada 120000 \
  --n-steps 3 --train-freq 2 --target-update-interval 500 --learning-rate 0.0004 \
  --epsilon-inicial 0.50 --epsilon-final 0.03 --recompensa shaping --graficas

python -m "$M" --modo entrenar --entorno 2 --seed 42 --run-id replica-e2 \
  --timesteps 320000 --evalua-cada 40000 --checkpoint-cada 160000 \
  --n-steps 3 --train-freq 2 --target-update-interval 500 --learning-rate 0.0004 \
  --epsilon-inicial 0.22 --epsilon-final 0.03 --recompensa shaping-valor --graficas

python -m "$M" --modo entrenar --entorno 3 --seed 17 --run-id replica-e3 \
  --timesteps 400000 --evalua-cada 40000 --checkpoint-cada 200000 \
  --n-steps 3 --train-freq 2 --target-update-interval 500 --learning-rate 0.0002 \
  --epsilon-inicial 0.22 --epsilon-final 0.03 --recompensa shaping-valor --graficas \
  --transferir "$R/entorno_2/replica-e2_seed_42/mejor_modelo.zip"
```

El checkpoint de validación es `mejor_modelo.zip` y el último es
`dqn_model.zip`. Para mover un modelo se necesita también su
`configuracion.json`. Las pruebas de visualización leen la política
determinista y usan el render oficial. El argumento `--grabacion`
escribe GIFs y un CSV con los episodios. Con `--escenarios` se
reproducen las semillas completas guardadas en los CSV de evaluación.

Para evaluar y visualizar cualquiera de los tres modelos seleccionados ya
guardados:

```bash
M=final_practice.src.sesion_2.main
R=final_practice/src/sesion_2/experiments/resultados

for nivel in 1 2 3; do
  case "$nivel" in
    1) corrida=shaping-n3-lineal_seed_42 ;;
    2) corrida=valor-n3-lineal_seed_42 ;;
    3) corrida=transfer-valor-n3-lr2_seed_17 ;;
  esac
  carpeta="$R/entorno_$nivel"
  modelo="$carpeta/$corrida/mejor_modelo.zip"
  python -m "$M" --modo evaluar --entorno "$nivel" --modelo "$modelo" \
    --conjunto test --episodios-eval 384 --resultados "$carpeta/test_repetido"
  python -m "$M" --modo visualizar --entorno "$nivel" --modelo "$modelo" \
    --grabacion --episodios-eval 3 --resultados "$carpeta/demostraciones"
done
```

Los resultados originales están en `test_definitivo/`, las curvas en
`comparacion_final.png` y los ejemplos de éxito y fallo en `grabaciones/`
dentro de cada nivel. Para comprobar las colocaciones del nivel 3:

```bash
python -m final_practice.src.sesion_2.experiments.auditar_colocaciones \
  "$R/entorno_3" --salida "$R/entorno_3/auditoria_repetida.json"
```

Para continuar la última ejecución elegida del nivel 3 con su replay:

```bash
python -m "$M" --modo entrenar --entorno 3 --seed 17 --run-id continuacion-e3 \
  --timesteps 200000 --evalua-cada 40000 --checkpoint-cada 100000 --graficas \
  --reanudar "$R/entorno_3/transfer-valor-n3-lr2_seed_17/checkpoints/dqn_400000_steps.zip"
```

## Notas de las comparaciones

- Nivel 1. Se compararon recompensa base y shaping a 120.000 interacciones,
  con la misma semilla. Después se compararon los programas lineal y de
  tres fases con dos semillas y se hizo una prueba de representación
  compacta con una semilla. Se mantuvo la configuración de mayor éxito
  medio en selección y se resolvió el empate por duración.
- Nivel 2. Se compararon base, shaping de distancia y shaping de valor con
  presupuestos de 320.000 interacciones. La variante de cinco pasos probada
  no produjo éxitos en selección. Entre el shaping de distancia y el de
  valor también cambió el epsilon inicial, por lo que la comparación
  estima el efecto de la configuración en conjunto. Los dos pilotos `transfer-valor-n3` de
  este nivel quedaron fuera de selección. La carga del origen se hacía
  después de inicializar el destino, de modo que SB3 fijaba de nuevo la
  semilla global. El código final carga el origen primero. El modelo elegido
  en este nivel se entrenó desde cero.
- La transferencia entre los niveles 2 y 3 conserva las entradas, las
  salidas y los pesos iniciales de la red. Inicializa el optimizador y
  el replay para la tarea nueva. Si se pasa del nivel 1 al 2, se copian
  las capas compatibles, se añaden a cero los pesos de entrada para la fase y
  los márgenes de entrega, y se inicializa la nueva salida de soltar.
- Nivel 3. Se hicieron seis corridas de 400.000 interacciones. Se comparó
  entrenamiento desde cero, transferencia con el mismo learning rate y
  transferencia reduciendo únicamente ese parámetro a 0,0002. Los
  éxitos medios en selección fueron 94,06 %, 93,13 % y 98,75 %,
  respectivamente. En la última configuración, la semilla 17 ganó el
  desempate por duración y se usó en test.

## Test independiente

| Nivel | Éxitos | Choques | Entregas fallidas | Truncamientos | Pasos de éxito, media ± DE |
|---|---:|---:|---:|---:|---:|
| 1 | 381 de 384 | 0 | — | 3 | 13,77 ± 7,82 |
| 2 | 375 de 384 | 0 | 6 | 3 | 38,91 ± 7,58 |
| 3 | 378 de 384 | 0 | 0 | 6 | 38,26 ± 8,90 |

## Segunda ronda · Cierre v2

El banco 4242 queda como diagnóstico histórico. Los 22 entrenamientos y los
tres modelos de la primera ronda se conservan en sus carpetas. El manifiesto
`resultados/cierre-v2/sha256_originales.txt` identifica sus 379 archivos.

### Protocolo registrado

El archivo `protocolo_cierre.json` se fijó antes del primer entrenamiento.
Las nuevas corridas usan validación periódica de 96 episodios con raíz
19032627 y selección con 512 episodios y raíz 19039113. Ambas usan un corte
auxiliar de 256 pasos. Se compararon los tres modelos de cada nivel en
los mismos escenarios de validación y selección.

La selección compara éxito, choques, entregas fallidas y exceso medio de
pasos en los éxitos, en ese orden. La media de las dos semillas de la
configuración y su mejor semilla deben superar al original para sustituirlo.
En caso de empate se conserva el original. La validación de checkpoints
usa el mismo orden y toma la duración de los éxitos como último criterio.
El BFS se ejecuta fuera del entrenamiento. El test de cierre usa la raíz
19034242, 1.000 episodios por nivel y el horizonte oficial de 20.000 pasos.
`congelado.json` registra los hashes de los tres modelos y configuraciones
antes de generar ese banco.

La variante `geometrica-binaria`, versión `geometria-binaria-v2`, añade un
bit de recogida a las 15 entradas del nivel 1. En los otros niveles añade
dos bits a las 18 existentes, uno de recogida y otro de pertenencia al
rectángulo de entrega. El prefijo anterior permanece idéntico. Los bits se
calculan sobre la observación `float32` y usan comparaciones inclusivas.
El redondeo puede colocar una observación a otro lado de la frontera
física a distancia submicrométrica. La política sigue siendo greedy sobre
todas las acciones. Los niveles 1 y 2 parten de cero. El nivel 3 transfiere
el mismo modelo original del nivel 2 en ambas semillas. Inicializa las
columnas nuevas a cero y comienza con un buffer y un optimizador nuevos.

### Referencia y diagnóstico

El BFS restaura cada semilla en el simulador. Expande movimientos con los
mismos incrementos y comprobaciones de colisión, recogida y entrega, a
partir de las coordenadas físicas recuperadas. La fase de carga basta para
la referencia porque la identidad del objeto portado no altera movimientos
ni la validez de la entrega. Se repiten todas las rutas calculadas en el
simulador y se comprueban evento final y longitud. La eficiencia individual
es `T_min / T_DQN` en un éxito y cero en un fallo. El exceso se calcula
solo para éxitos. Los JSON incluyen percentiles e intervalos de Wilson.

El diagnóstico guarda posiciones físicas, observación, entradas de la red,
todas las Q, acción y evento por paso. Si el estado físico completo se
repite, localiza el periodo. Esta salida anticipada es exclusiva del
diagnóstico. La evaluación definitiva ejecuta los 20.000 pasos de cada
episodio truncado.

| Banco 4242 | E1 | E2 | E3 |
|---|---:|---:|---:|
| Pasos mínimos medios en éxitos | 12,5354 | 37,4960 | 34,6190 |
| Exceso medio de pasos | 1,2336 | 1,4160 | 3,6455 |
| Mediana del exceso | 1 | 1 | 1 |
| Óptimas entre los éxitos | 177/381 | 152/375 | 135/378 |
| Eficiencia condicionada | 90,513 % | 96,485 % | 91,522 % |
| Exceso máximo | 15 | 11 | 34 |

El diagnóstico reprodujo los 18 fallos de ese banco. En E1 los tres ciclos
verticales incluyen una posición de recogida válida, con mínimos de 2, 1
y 2 acciones. En E2 las seis sueltas ocurrieron entre 8,990970 y
8,999638 m. Todas podían entrar en la zona con un paso arriba. Las otras
tres incidencias fueron dos ciclos de movimiento y una suelta repetida sin
carga. En E3 las seis incidencias ocurrieron antes de recoger. Hubo dos
ciclos verticales, tres repeticiones de coger fuera de alcance y una de
soltar sin carga.

### Elección por validación

| Nivel | Original | Binaria 42 | Binaria 17 | Decisión |
|---|---:|---:|---:|---|
| 1 | 506/512 | 509/512 | 509/512 | Binaria 17 por menor exceso medio |
| 2 | 499/512 | 480/512 | 510/512 | Original por mayor éxito que la media candidata |
| 3 | 500/512 | 508/512 | 502/512 | Binaria 42 por mayor éxito |

La variante binaria E2 eliminó las entregas fallidas en ambas semillas del
banco de selección. Las dos semillas tuvieron cuatro y un choques,
respectivamente, frente a cero del original. La variabilidad entre las
semillas y el criterio registrado sostienen la conservación del original.

| Modelo congelado | Entradas | Semilla | Paso del checkpoint | Presupuesto de corrida | Experiencia previa |
|---|---:|---:|---:|---:|---:|
| E1, binaria | 16 | 17 | 180.000 | 240.000 | 0 |
| E2, original | 18 | 42 | 320.000 | 320.000 | 0 |
| E3, binaria | 20 | 42 | 360.000 | 400.000 | 320.000 de E2 |

Los tres conservan la MLP de 128 × 128, el replay de 100.000 con lotes de
64, gamma 0,99 y el backup de tres pasos. Se actualizan cada dos
interacciones y sincronizan la red objetivo cada 500. Los learning rates
son 0,0004 en E1 y E2, y 0,0002 en E3. Las seis corridas del cierre
sumaron 1.920.000 interacciones nuevas. Las curvas históricas y las del
cierre muestran sus respectivos bancos periódicos. La comparación común
está en `validacion_comun/` y `seleccion/` de cada nivel.

### Comandos de reproducción

Desde la raíz, activa el entorno de Python. Para repetir el cierre en una
raíz distinta conservando los resultados existentes:

```bash
R=final_practice/src/sesion_2/experiments/resultados
R2=/tmp/replica-almacen-cierre
M=final_practice.src.sesion_2.experiments
mkdir -p "$R2/cierre-v2"
for n in 1 2 3; do
  ln -s "$PWD/$R/entorno_$n" "$R2/entorno_$n"
done
cp final_practice/src/sesion_2/experiments/protocolo_cierre.json \
  "$R2/cierre-v2/protocolo.json"

for n in 1 2 3; do
  for seed in 42 17; do
    python -m "$M.cierre" --resultados "$R2" --modo entrenar --entorno "$n" --seed "$seed"
  done
  python -m "$M.cierre" --resultados "$R2" --modo seleccionar --entorno "$n"
done
python -m "$M.cierre" --resultados "$R2" --modo congelar
for n in 1 2 3; do
  python -m "$M.cierre" --resultados "$R2" --modo test --entorno "$n"
done
```

En las corridas originales del cierre las dos semillas de cada nivel se
ejecutaron en paralelo y los niveles en orden. Los parámetros y comandos
efectivos de cada corrida están en `configuracion.json`. Cada conjunto de
test y cada corrida generan un directorio exclusivo.

Para reproducir eficiencia y diagnóstico históricos, usa el CSV
`$R/entorno_N/test_definitivo/episodios_eval.csv` y el modelo original
indicado en `protocolo_cierre.json`:

```bash
n=1
csv="$R/entorno_$n/test_definitivo/episodios_eval.csv"
modelo="$R/entorno_1/shaping-n3-lineal_seed_42/mejor_modelo.zip"
python -m "$M.eficiencia" --entorno "$n" --episodios "$csv" \
  --salida "$R2/historico/entorno_$n"
python -m "$M.diagnostico" --entorno "$n" --modelo "$modelo" --episodios "$csv" \
  --salida "$R2/historico/entorno_$n/diagnostico"
```

La prueba se ejecutó en CPU con Python 3.11, Gymnasium 1.3.0, SB3 2.9.2,
PyTorch 2.15.0, NumPy 2.4.6, Matplotlib 3.11.2 y Pillow 12.3.0.
El paquete de entrega usa rutas relativas y contiene los pesos congelados.

### Test definitivo del cierre

Cada pareja se evaluó con los mismos 1.000 escenarios. E2 tiene una sola
evaluación porque el modelo elegido y el original tienen el mismo hash.

| Nivel y modelo | Éxitos | IC 95 % Wilson | Choques | Entregas fallidas | Truncamientos | BFS medio en éxitos | DQN medio en éxitos | Exceso medio | Eficiencia global |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| E1 original | 987/1.000 | 97,79–99,24 % | 0 | 0 | 13 | 12,657 | 13,975 | 1,318 | 88,43 % |
| E1 binaria | 992/1.000 | 98,43–99,59 % | 0 | 0 | 8 | 12,495 | 12,860 | 0,365 | 96,68 % |
| E2 original y definitivo | 971/1.000 | 95,87–97,97 % | 0 | 18 | 11 | 37,449 | 38,878 | 1,429 | 93,67 % |
| E3 original | 974/1.000 | 96,22–98,22 % | 0 | 1 | 25 | 35,348 | 39,332 | 3,984 | 88,60 % |
| E3 binaria | 988/1.000 | 97,91–99,31 % | 0 | 0 | 12 | 35,366 | 38,886 | 3,519 | 90,94 % |

En E1 hubo 13 escenarios que solo resolvió la binaria y 8 que solo resolvió
la original. En E3 fueron 26 y 12. Las rutas óptimas pasaron de 428 a 808
en E1 y de 342 a 517 en E3. E2 tuvo 431. El extremo superior de Wilson
para choques con cero observaciones en 1.000 episodios es 0,38 % por nivel.
Los resultados de test se conservaron con la selección ya congelada.

En E1 quedan seis ciclos de movimiento y dos repeticiones de coger fuera
de alcance. En E3 quedan nueve ciclos de movimiento, dos repeticiones de
coger fuera de alcance y una de soltar sin carga. En E2 persisten las
sueltas fuera de zona y once bloqueos. Las políticas de la red todavía
pueden repetir una acción válida como elección de DQN durante todo el
horizonte, y el redondeo de la observación limita la resolución física de
los indicadores binarios.

`resultados/cierre-v2/entrega-sesion2.zip` incluye los tres modelos,
sus configuraciones, el código de carga, cinco evaluaciones emparejadas,
curvas, CSV, JSON, diagnósticos y seis GIF. El directorio
`entrega-sesion2/` presenta el mismo contenido sin comprimir. Se cargaron
y ejecutaron los tres modelos al extraer el ZIP fuera del repositorio.
Para reconstruir el paquete con otra ruta:

```bash
python -m "$M.empaquetar_cierre" --resultados "$R" \
  --salida "$R/cierre-v2/entrega-repetida"
```
