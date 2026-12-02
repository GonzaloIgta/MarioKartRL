# ESTRATEGIA — Fases de aprendizaje (Mario Kart Wii, BTR)

Documento en construcción: se va rellenando fase a fase según lo que se define. Lo marcado como **PENDIENTE** aún no está decidido.

## Objetivo

1. Primero: **ganar la carrera** (Luigi Circuit, 150cc, CPUs difíciles).
2. Después, una vez ganada de forma fiable: **conseguir el mejor tiempo**.

**Hardware:** GPU ≥ RTX 3080.
**Enfoque:** currículo por fases; cada fase define qué rewards se usan y cuándo se pasa a la siguiente.
**Catálogo de rewards posibles:** `wii-rl-rewards-posibles.html`.

## Decisión transversal: acción de objeto disponible desde el principio

El botón de objeto forma parte del espacio de acciones desde la fase 1, aunque no se premie su uso hasta la fase 4. Motivo: la capa de salida de la red tiene una neurona por acción, y así no hay que ampliarla ni arriesgar el warm start entre fases. En las fases 1–3 el botón existe pero no se pulsa en carrera (ver "Objetos en las fases 1–3").

- Hoy hay 40 acciones (stick × R × Up × L). Si el botón de objeto es una dimensión nueva, pasan a 80.
- Para mantener compatibles los índices antiguos, el factor nuevo debería ser el de mayor peso al codificar (`acción // 40`).
- **Pendiente de comprobar al implementar:** qué hace hoy el botón `L` (podría ser ya el de objeto, y entonces no hay que añadir nada) y qué botón usa Mario Kart Wii con el mando GC para usar objetos.

---

## Fase 1 — Aprender a avanzar sin chocar ni quedarse atascado

El modelo parte de cero y "tonto". Meta de la fase: que avance por la pista, sin chocar contra las paredes y sin quedarse atascado.

| Elemento | Decisión |
|---|---|
| Avanzar | Reward por **«Progreso a máximo»**: solo se paga cuando `RaceCompletion` supera el máximo alcanzado hasta ahora. Ir y venir en bucle no da nada. |
| No avanzar | **Penalización pequeña por frame** cuando `RaceCompletion` no sube respecto al frame anterior (con un umbral pequeño por el ruido). Ir marcha atrás cuesta lo mismo que estar parado. Cubre también ir en sentido contrario a la pista. |
| Retroceder | No resta por sí mismo el progreso ganado; simplemente deja de sumar (y paga la penalización de "no avanzar"). |
| Atasco | **Timeout de 700 frames** sin avanzar: `-1` y fin de episodio (terminal). Es el valor actual del repo. |
| Choque con muro | **Penalización por flanco** (una sola vez al empezar el roce con la pared), usando `wall_collide`. |
| Fuera de pista | **Se juzga por el resultado de cada salida a la hierba** (tierra u otro terreno lento). Al volver a la pista se compara lo que ha avanzado con lo que habría avanzado por la pista en ese tiempo. Si ha sido un atajo de verdad, nada. Si no, **penalización fuerte** proporcional al tiempo perdido. Solo con la carrera en marcha. |
| Caída al vacío | **Penalización por flanco** al caerse de la pista (una vez por caída, al empezar). Mientras reaparece, además, sigue sumando la penalización de "no avanzar". |
| Mala salida | **Penalización única** si al empezar la carrera el agente no arranca: acelerar antes de tiempo hace que el kart se quede trompeando en la salida. |
| Salida con turbo | **Recompensa única** si consigue el turbo de salida (acelerar en el momento justo de la cuenta atrás). |
| Salto inútil | **Penalización muy pequeña por flanco** cada vez que pulsa `R` (salto) y ese salto no acaba en derrape. |
| Miniturbo | **Recompensa pequeña** cada vez que un derrape termina en miniturbo. Una vez por derrape. |

### Salida
Hoy solo 1 de los 8 savestates (s01) empieza antes de la salida, así que el agente casi no la practica.
- **Grabar savestates en la cuenta atrás** (intro o cuenta atrás), en carreras distintas para que cambie la semilla. En la fase 1, que sean ~20–25 % de los arranques.
- **Detección de mala salida:** cuando la carrera empieza (`stage` pasa a 2), si a los **90 frames (1,5 s)** el agente no ha avanzado un mínimo de `RaceCompletion`, se aplica la penalización una sola vez. Una salida normal ya ha avanzado en ese tiempo; una salida quemada, no.
- La penalización por "no avanzar" también empieza a contar desde `stage == 2`, así que una mala salida ya cuesta algo sin el término explícito. El término explícito la hace más visible.
- **Detección de salida con turbo:** con el mismo control a los 90 frames. Si el avance supera un umbral alto (el de una salida con turbo), se da la recompensa una sola vez. Quedan tres franjas: quemada (por debajo del umbral bajo, `-0.5`), normal (entre los dos, `0`) y con turbo (por encima del alto, `+0.5`). Si se localiza en memoria el temporizador de turbo del kart, es mejor detectarlo con él que con el avance.

#### Requisito: que el agente controle el acelerador en la cuenta atrás
Hoy `A` (acelerar) está **siempre pulsado**, también durante la cuenta atrás (`apply_action` en `DolphinScript.py`). Con eso el agente no puede elegir cuándo acelerar, que es justo lo que decide la salida: **no puede aprender el turbo ni evitar la salida quemada**. **Pendiente de comprobar:** en Dolphin, qué pasa hoy con `A` pulsado toda la cuenta atrás (probablemente sale quemada siempre).

Solución, sin añadir acciones a la red:
- **Solo mientras `stage < 2`** (intro y cuenta atrás), el bit de `L` de la acción se usa como `A`: `L` pulsado = acelerar, `L` suelto = no acelerar. Durante la cuenta atrás usar objeto no sirve de nada, así que no se pierde nada.
- Desde `stage == 2`, todo vuelve a ser como ahora: `A` siempre pulsado y `L` = usar objeto.
- El agente sabe en qué momento de la cuenta atrás está por los números grandes de la pantalla (3, 2, 1), que se deberían ver en la imagen de 140×75 con 4 frames apilados. **Pendiente de comprobar** mirando las observaciones guardadas.

### Saltos y derrape
Visto en el entreno base (paso ~3,5 M): el agente **pega saltitos todo el rato y no derrapa**. En moto, pulsar `R` da un salto; mantenerlo mientras gira inicia el derrape, y soltarlo tras cargar da el miniturbo. El agente decide `R` cada 4 frames: si cambia a menudo, salta una y otra vez; para derrapar tendría que mantenerlo ~10–15 decisiones seguidas girando. No lo aprende solo porque saltar casi no cuesta, el miniturbo da poco y tarde frente al progreso, y las acciones al azar le sueltan `R` a mitad de derrape.

Además, en la evaluación sin exploración (paso 3,25 M) el agente llega a ~2,85 vueltas pero tan lento (12º) que la carrera se cierra antes de que llegue a meta. Derrapar bien es la mayor ganancia de velocidad que le queda.

- **Salto inútil:** al pulsar `R` (flanco), si en los **30 frames** siguientes no ha empezado un derrape, se aplica la penalización una vez. Saltar para derrapar no cuesta nada.
- **Miniturbo:** al empezar el turbo del miniturbo (flanco del temporizador de miniturbo), se da la recompensa. Las motos solo tienen un nivel de miniturbo, así que no hay niveles que premiar distinto.
- **Que no se vuelva un fin en sí mismo:** la recompensa es pequeña frente al progreso, una por derrape y solo si el miniturbo llega a usarse (no por cargarlo). Si aun así el agente derrapa en rectas o zigzaguea para cobrarlo, poner un tope por vuelta.
- **Observación extra:** añadir a la observación si está derrapando y la carga del miniturbo (leídas de memoria). En la imagen de 140×75 en gris las chispas casi no se ven, así que la red no sabe si ya tiene el miniturbo cargado.

### Objetos en las fases 1–3 (decidido: `L` desactivado hasta la fase 4)
Visto en el entreno base: **gasta los objetos nada más cogerlos** (como `L` cambia casi en cada decisión, lo pulsa enseguida). Con una seta se tira a la hierba y con un plátano lo suelta delante de sí mismo. En las fases 1–3 no se premia usar objetos, así que solo estorban para aprender a conducir.

- **En las fases 1–3, `L` no hace nada en carrera.** La acción sigue existiendo (la red no cambia de tamaño y el warm start funciona), pero `apply_action` no pulsa `L`. El agente conduce sin usar objetos, aunque los coja de las cajas.
- **En la fase 4 se activa** y aprende a usarlos con sus propias recompensas.
- **Excepción:** durante la cuenta atrás, el bit de `L` controla el acelerador (ver "Salida"), también en las fases 1–3.
- **A vigilar en la fase 4:** parte sin ninguna idea de cuándo usar objetos. Para la red, el bit de `L` no hacía nada, así que al principio lo pulsará sin criterio. Si cuesta, dar algo más de exploración al empezar la fase 4 (`--eps_inicio` más alto que en el resto de cambios de fase).
- **Descartado:** dejar `L` activo y castigar el uso inútil (por ejemplo, que le golpee su propio plátano). Es más complicado y no evita que gaste las setas.

### Descartado en esta fase
- Reward por velocidad bruta.
- Penalización específica por velocidad = 0 (sustituida por la de "no avanzar" medida por progreso).

### Valores iniciales (a ajustar con los primeros entrenamientos)
- Progreso a máximo: `k = 10` sobre `RaceCompletion` (avanzar 0.1 ≈ +1, como un checkpoint actual).
- Muro: `-0.1` por flanco.
- No avanzar: `-0.001` por frame. Con frameskip 4, un término por frame pesa ×4 por acción del agente.
  - Un atasco completo suma `700 × -0.001 = -0.7`, por debajo del `-1` del timeout. Antes era `-0.002` (`-1.4`), que pesaba más que el propio timeout.
- Fuera de pista (decidido tras ver el entreno base: con cualquier turbo se tira a la hierba aunque no ataje):
  - Una **salida** va del primer frame con las ruedas en terreno lento hasta el primero de vuelta en la pista (o hasta caerse o acabar el episodio).
  - Al terminar la salida: `F` = frames fuera y `ΔRC` = lo que ha avanzado `RaceCompletion`. Lo esperado por pista es `F × v_ref`.
  - `v_ref` = ritmo de avance por pista. Al principio, fijo: 1 vuelta cada ~2000 frames (`0.0005` por frame). Después, el ritmo medio del propio agente por pista en sus últimas vueltas, así se vuelve más exigente según mejora.
  - Frames perdidos = `F − ΔRC / v_ref`. Si son ≤ 0, ha sido un atajo (ha avanzado al menos lo mismo que por pista): **no hay penalización**, con turbo o sin él.
  - Si son > 0: **`-0.01` por frame perdido**, con un tope de `-2` por salida. Es el doble de lo que vale ese avance (`+0.005` por frame), así que una salida mala sale cara: perder 1 s (60 frames) cuesta `-0.6`. Rozar la hierba un instante cuesta muy poco, porque apenas pierde tiempo.
  - Si la salida termina en **atasco (timeout) o caída**, no se aplica: ya la castigan esas reglas, y así un atasco en la hierba sigue costando menos que el `-1` del timeout más lo acumulado por no avanzar (`-1.7`), como en el resto de atascos.
  - Sustituye a la penalización por frame que había antes (`-0.001` por frame en hierba) y a la excepción de la fase 4 para el turbo: ahora un atajo con seta bien hecho no se castiga en ninguna fase.
- Caída al vacío: `-0.5` por caída.
- Mala salida: `-0.5`, una vez por carrera.
- Salida con turbo: `+0.5`, una vez por carrera. Simétrico con la mala salida y pequeño frente al progreso de una vuelta (+10), para que no compense arriesgar la salida a costa de lo demás.
- Salto inútil: `-0.02` por salto (unos 4 frames de progreso). Basta para que deje de saltar sin motivo, sin que le dé miedo derrapar.
- Miniturbo: `+0.1` por miniturbo (unos 20 frames de progreso), del orden de lo que gana en velocidad.

### Puntos a comprobar al implementar
- `wall_collide` es un bitfield (`m_types`): verificar qué bit corresponde realmente al muro antes de usarlo.
- Aplicar la penalización de "no avanzar" solo cuando la cuenta atrás (`countdownTimer`) haya terminado; no castigar la salida.
- Comprobar que `RaceCompletion` no salta al cambiar de vuelta ni en respawns.
- Vigilar que la suma de penalizaciones durante un atasco no supere el `-1` del timeout (con `-0.001` por frame suma `-0.7`; si se cambia el valor o el timeout, recalcularlo).
- Fuera de pista: localizar en memoria el tipo de suelo que pisan las ruedas (en los datos de colisión del kart). En Mario Kart Wii el terreno lento son los tipos de colisión de offroad débil, normal y fuerte. Comprobarlo en Dolphin conduciendo a mano por hierba y por asfalto. `DolphinScript.py` ya lee `isTouchingOffroad`: comprobar si sirve.
- Fuera de pista: medir `v_ref` real en Luigi Circuit (frames por vuelta conduciendo bien) y comprobar con un atajo conocido hecho a mano con seta que la regla no lo castiga.
- Caída al vacío: usar el flanco de `bitfield0 & 0x10` ("fuera de pista antes de reaparecer", ver REVISION_ESTRATEGIA.md). Comprobar en Dolphin que se activa al caer y no en otros casos.
- Mala salida y salida con turbo: comprobar cuánto avanza `RaceCompletion` en 90 frames con una salida quemada, una normal y una con turbo, y fijar los dos umbrales entre ellas.
- Saltos y derrape: localizar en memoria el estado de derrape del kart (salto, derrapando) y la carga y el temporizador del miniturbo (en el movimiento del kart). Comprobar en Dolphin, jugando a mano, que el salto, el derrape y el miniturbo se distinguen bien.

### Criterio de paso a la fase 2
Medido en evaluación (`--eval_envs 10`, sin exploración), desde savestates con salidas distintas:

- **Vuelta completa:** ≥ 80 % de los episodios llegan a `RaceCompletion ≥ 2.0`.
- **Atascos:** < 10 % de los episodios terminan por el timeout de 700 frames.
- **Choques:** media de choques con muro por vuelta ≤ **tope de choques** (umbral decreciente, ver abajo).
- **Estabilidad:** se cumple en ≥ 3 evaluaciones seguidas.

#### Tope de choques decreciente (decidido)
El tope empieza siendo permisivo y se va endureciendo a medida que el modelo completa vueltas:

```
tope = max(2, 50 − V)
```

- `tope`: máximo de choques con muro por vuelta permitido para dar el criterio por cumplido.
- `V`: vueltas completadas acumuladas en las evaluaciones de la fase 1 (cada vez que un episodio de evaluación cruza una vuelta, `V` sube en 1). Nunca baja, así que el tope solo puede bajar.
- Empieza en **50**, baja **1 por cada vuelta completada** y se queda en un mínimo de **2 choques por vuelta**.
- Ejemplo: con `--eval_envs 10` y un 80 % de vueltas completadas, cada evaluación suma unas 8 vueltas, así que el tope llega al mínimo tras unas 6 evaluaciones buenas.
- Valores decididos: 50 de inicio, -1 por vuelta, mínimo 2. Se pueden ajustar al ver cuántos choques hace el modelo en las primeras evaluaciones.

Si a ~5M pasos no hay mejora clara, revisar el diseño de la reward antes de entrenar más.

---

## Fase 2 — Completar la carrera entera (3 vueltas)

Parte del modelo de la fase 1 (warm start). Meta de la fase: pasar de una vuelta limpia a terminar la carrera completa de forma consistente.

| Elemento | Decisión |
|---|---|
| Base | Se mantiene todo lo de la fase 1: progreso a máximo, penalización por no avanzar, timeout de 700 frames y penalización por choque con muro. |
| Vuelta completada | **Bonus por flanco** (una vez al cruzar cada vuelta). |
| Meta | **Reward al cruzar la meta** (`RaceCompletion ≥ 4.0`) y fin de episodio (terminal). Valor del repo: `(13 - posición) / 2` (1º = +6, 12º = +0.5). Primer contacto con la posición, sin exigir ganar todavía. |
| Carrera acabada sin llegar a meta | `-1` y terminal (`race_stage == 4`), como en el repo. |

### Componente de velocidad (implícito)
No se añade ninguna reward de velocidad en esta fase. Aun así, la velocidad entra de forma indirecta:
- La reward de meta depende de la posición, y la posición depende de lo rápido que se vaya frente a las CPUs.
- La penalización por no avanzar y el descuento (`discount 0.997`) hacen que tardar más cueste algo.

Es una presión débil. La optimización explícita del tiempo queda para una fase posterior.

### Valores iniciales (a ajustar)
- Bonus por vuelta completada: **+2** por flanco.
- Meta: `(13 - posición) / 2`, **sumada** al resto de la reward del paso (no sobrescribe, a diferencia del repo).

### Puntos a comprobar al implementar
- Mantener la escala total de reward en un orden de magnitud parecido al de la fase 1 (un checkpoint actual vale +1, unas 30 por carrera). Si se dispara, se desajusta la Q ya aprendida.
- En el repo, la reward de meta **sobrescribe** `reward` (`=`, no `+=`). Aquí se decidió **sumarla**: cambiar ese `=` por `+=` en `get_reward_terminal_trun`.
- Comprobar que `currentLap` y `RaceCompletion` cambian bien al cruzar cada vuelta, para disparar el bonus una sola vez.

### Criterio de paso a la fase 3
Medido en evaluación (`--eval_envs 10`, sin exploración):
- ≥ 90 % de las carreras llegan a meta (`RaceCompletion ≥ 4.0`).
- Atascos < 5 %.
- Se cumple en ≥ 3 evaluaciones seguidas.

---

## Fase 3 — Ganar la carrera

Parte del modelo de la fase 2 (warm start). Meta: pasar de terminar la carrera a ganarla. Con la reward de meta actual, `(13 - posición) / 2`, ganar apenas se distingue de quedar segundo (+6 frente a +5.5); esta fase refuerza esa diferencia.

| Elemento | Decisión |
|---|---|
| Base | Se mantiene todo lo de las fases 1 y 2. |
| Bonus por quedar 1º | **+4** sumado en meta (el 1º vale +10 frente a +5.5 del 2º). |
| Adelantamientos | **Por flanco y asimétricos:** +0.3 al ganar un puesto, **-0.5** al perderlo. Perder un puesto cuesta más de lo que da recuperarlo, así que adelantar y dejarse adelantar en bucle sale a pérdida. Pequeño frente al +1 de los checkpoints para no dominar al progreso. |

### Descartado en esta fase
- Posición como reward densa en cada frame: señal más fuerte y más fácil de explotar; los adelantamientos por flanco cubren lo mismo con menos riesgo.

### Entrenamiento
- Warm start desde el modelo de la fase 2.
- Reducir `lr` (p. ej. 1e-4 → 5e-5) y mantener la exploración baja.
- Evaluar desde todos los savestates, incluidos los que salen en última posición.

### Riesgos a vigilar
- Que el agente se vuelva agresivo y choque con las CPUs o arriesgue en exceso para adelantar. Seguir midiendo choques por vuelta.

### Criterio de paso a la fase 4
Medido en evaluación, sin exploración:
- ≥ 80 % de victorias sobre ≥ 50 carreras, repartidas entre todos los savestates.
- ≥ 90 % de carreras terminadas.
- Se cumple en ≥ 3 evaluaciones seguidas.

---

## Fase 4 — Mejor tiempo (con objetos)

Parte del modelo de la fase 3 (warm start). Meta: bajar el tiempo de carrera sin dejar de ganar, usando bien los objetos (atacar y defenderse). Se mantiene todo lo de las fases 1, 2 y 3.

| Elemento | Decisión |
|---|---|
| Premio por vuelta | Al cerrar cada vuelta, premio **proporcional a lo que baje del tiempo de vuelta medio de referencia**. La referencia es el tiempo medio de vuelta al final de la fase 3 y se actualiza cada vez que mejora en evaluación. No se compara con la vuelta anterior, porque la 1ª vuelta lleva la salida y siempre es más lenta. |
| Premio de tiempo total | Al llegar a meta, premio proporcional a lo que baje del **tiempo medio de carrera de la fase 3**. |
| Usar setas | **Sin premio directo.** Un premio por seta haría que las gastara nada más cogerlas. El premio de tiempo ya enseña a guardarlas para usarlas donde más renten (atajos). |
| Fuera de pista con turbo | **Sin regla aparte.** La regla de fuera de pista de la fase 1 juzga cada salida por el resultado: un atajo con seta que gana terreno no se castiga, y tirarse a la hierba con turbo sin atajar sí. |
| Golpear a una CPU | **+0.3** si una CPU empieza a girar en los **2 s** siguientes a que el agente lance un objeto. Una sola vez por objeto lanzado. |
| Ser golpeado | **-0.3** cada vez que el agente es golpeado (su kart empieza a girar o cae). Por flanco. |
| Defensa | Sin premio directo por llevar un objeto detrás. Con el castigo por ser golpeado debe aprender solo a esquivar, llevar plátano o concha detrás, usar los triples y guardar uno para romper una concha roja (lanzándolo hacia atrás cuando salga el aviso). |

### Observación extra
A 140×75 en escala de grises el agente no distinguirá qué objeto lleva ni el aviso de concha roja. Se añaden a la observación, leídos de memoria:
- Objeto que lleva (tipo y cantidad, para los triples).
- Aviso de concha roja (o de objeto que viene a por él).

### Acciones
- **Activar `L` en carrera** (en las fases 1–3 estaba desactivado).
- Comprobar si las 40 acciones actuales permiten **stick abajo + objeto** (lanzar hacia atrás). Si no, añadir esa combinación.

### Valores iniciales (a ajustar)
- Premios de tiempo: escala por definir, del orden del bonus por vuelta (+2) para no desajustar la Q aprendida.
- Golpear CPU: +0.3. Ser golpeado: -0.3.

### Puntos a comprobar al implementar
- Localizar en memoria el estado de giro de las CPUs (o, si existe, quién lanzó el objeto que las golpea), para el +0.3.
- Localizar el estado de giro o caída del kart del agente, para el -0.3.
- Localizar el objeto que lleva el agente, su cantidad y el aviso de concha roja.
- Localizar el tiempo de vuelta y el tiempo total de carrera.

### Criterio de fin
Medido en evaluación, sin exploración:
- El tiempo medio de carrera **deja de mejorar en 3 evaluaciones seguidas**.
- Sin bajar en ningún momento del **80 % de victorias**.

---

## Antes de entrenar
- **Evaluación greedy** (sin exploración): hecha en `evaluar.py`. Juega una partida desde cada savestate sin acciones al azar ni ruido de la red, y puede correr a la vez que el entreno. Mide puntuación, hasta qué vuelta llega, cuánto avanza, % de metas, % de victorias y % de atascos. Falta añadirle los choques con muro por vuelta y el contador `V` de la fase 1.
- **Entrenar también con la recompensa original del repo** como base de comparación, para saber si el currículo por fases mejora de verdad.

---

## Estado de la implementación

**Fase 1, primera tanda (hecha):** `python BTR.py --fase 1` (con `--fase 0`, o sin la opción, es la recompensa original del repo).
- Progreso a máximo, no avanzar, timeout de 700 frames, choque con muro (`bitfield0 & 0x60`, con filtro de 15 frames para no contar varias veces un roce), caída (`bitfield0 & 0x10`) y fuera de pista juzgado por el resultado. Todo solo con `stage == 2`.
- Fuera de pista: el ritmo de referencia es desde el principio el **ritmo propio del agente por pista** (media de ~6000 frames), no el fijo de 2000 frames por vuelta. Con el fijo, un agente lento recibía castigo en cada salida aunque no perdiera tiempo respecto a su ritmo. Una salida no acaba hasta 5 frames seguidos en asfalto (la marca de hierba parpadea).
- La detección de hierba del repo original (`isTouchingOffroad`) **nunca funcionaba**: no se leía `surfaceFlags` de memoria. Ya se lee.
- Acelerador con el bit de `L` en la intro y la cuenta atrás, y `L` desactivado en carrera (fases 1–3).
- Cada partida manda un resumen (savestate, motivo del final, avance, choques, salidas a la hierba, recompensa por término) que va a TensorBoard (`recompensa/...`, `partida/...`), a `partidas.csv` y a `evaluar.py --fase 1`.
- Probado con `evaluar.py --fase 1` y el modelo base del paso 3,25 M: los términos se activan y tienen valores razonables. Ese modelo pasa ~35 s por vuelta en la hierba. Ya no se queda quemado en la salida de s01.

**Segunda tanda (hecha):** salida, salto inútil, miniturbo e indicador de derrape en la imagen. Direcciones comprobadas con el modo sonda (`evaluar.py --sonda drift|start`: mandos fijos y registro de memoria por frame):
- Inicio de salto: `bitfield0 & 0x80` (un frame). En el aire: `0x80000`.
- `KartMove+0xFC` estado del derrape (0 nada, 1 derrapando, 2 miniturbo listo), `+0xFE` carga del miniturbo (hasta 270; sube 5 por frame girando cerrado y 2 abriendo), `+0x102` turbo del miniturbo (empieza en 31 al soltar con el miniturbo listo). Soltar antes de 270 no da turbo.
- Salida: `stage` 1 es la cuenta atrás (240 frames) y `stage` 2 empieza en el "¡YA!" (el contador de frames de carrera arranca ahí). Avance en los 90 frames tras el "¡YA!": pulsar el acelerador en cualquier momento probado de la cuenta atrás (0–220 frames) quema la salida (0,0000, ~2 s parado); pulsar justo en el "¡YA!" da 0,0099 y cada frame de retraso es peor. **No se ha visto ningún turbo de salida**: si existe, está en los últimos 20 frames de la cuenta atrás.
- Umbrales: mala salida si avanza < 0,001 (−0,5); salida con turbo si > 0,0125 (+0,5, **provisional** hasta ver un turbo real).
- Salto inútil −0,02 si en 30 frames no empieza a derrapar; miniturbo +0,1 al empezar su turbo.
- Indicador de derrape: bloque de 3×12 píxeles arriba a la izquierda de la imagen (negro sin derrape, más claro según la carga, blanco con el miniturbo listo). Así la red no cambia.
- Corregido: el timeout no saltaba al empujar contra un muro (el avance sube muy poco y reiniciaba el contador). Ahora solo lo reinicia un avance de al menos 0,002.

**Falta:** el contador `V` y el criterio de paso a la fase 2 en `evaluar.py`; confirmar el turbo de salida.

**Aprendido al probar:** las partidas no son deterministas, aunque la política no tenga azar: el mismo modelo desde el mismo savestate da resultados distintos. Por eso `evaluar.py` juega 3 partidas por savestate.

## PENDIENTE: cambios de código

Lista original de cambios. La fase 1 está hecha en parte (ver "Estado de la implementación"). Basado en `DolphinScript.py`, `DolphinEnv.py` y los argumentos de `BTR.py`.

**`DolphinScript.py`**
- Progreso a máximo: sustituye a los checkpoints discretos; guardar el máximo de `RaceCompletion` por episodio.
- No avanzar: penalización por frame cuando `RaceCompletion` no sube, solo tras terminar `countdownTimer`.
- Timeout de 700 frames: hoy cuenta frames sin cruzar un checkpoint (`frames_since_chkpt`); reescribirlo como frames sin batir el máximo.
- Choque con muro: leer `wall_collide`, comprobar qué bit es el muro y cobrar por flanco (guardar el estado previo).
- Fuera de pista: leer el tipo de suelo bajo las ruedas; al salir de la hierba, comparar `ΔRC` con `F × v_ref` y penalizar los frames perdidos (`-0.01` cada uno, tope `-2`). Llevar la media de `v_ref` por pista.
- Caída al vacío: flanco de `bitfield0 & 0x10`.
- Mala salida y salida con turbo: guardar `RaceCompletion` al pasar `stage` a 2 y comparar a los 90 frames con los dos umbrales.
- Acelerador en la cuenta atrás: en `apply_action`, mientras `stage < 2`, poner `A` = bit de `L` y no pulsar `L`.
- Objetos: en `apply_action`, con `stage == 2`, no pulsar `L` salvo en la fase 4 (depende del selector de fase).
- Salto inútil: guardar el frame de cada flanco de `R` y, si a los 30 frames no hay derrape, penalizar.
- Miniturbo: flanco del temporizador de miniturbo. Añadir a la observación el estado de derrape y la carga del miniturbo.
- Bonus por vuelta (+2): detectar el cambio de `currentLap`.
- Meta: cambiar `=` por `+=` y añadir el bonus por quedar 1º (+4).
- Adelantamientos: guardar `race_position` previo y comparar (+0.3 al ganar puesto, -0.5 al perderlo).
- Fase 4: premios de tiempo por vuelta y en meta frente a la referencia, +0.3 por golpear CPU, -0.3 por ser golpeado.
- Fase 4: añadir a la observación el objeto que lleva (y cantidad) y el aviso de concha roja.
- Acción de objeto: ampliar `define_action_space` y `apply_action` (40 → 80 acciones, o menos si `L` ya es el botón de objeto).

**`DolphinEnv.py`**
- El espacio de acciones está fijado en `Discrete(40)`; ajustarlo.

**Selección de fase**
- Hoy la reward es única. Hace falta un mecanismo para activar las rewards por fase. Como el script corre dentro de Dolphin, decidir cómo se le pasa la configuración (parámetro, fichero…).

**`BTR.py`** (por comprobar)
- Que se pueda continuar desde un modelo guardado (warm start entre fases).
- Que la capa de salida tome el número de acciones del entorno y no un 40 fijo.
- Métricas de evaluación de los criterios de paso: % de vueltas, victorias, carreras terminadas, atascos y choques por vuelta.
- Contador `V` de vueltas completadas en evaluación (fase 1) para calcular el tope de choques decreciente.
- Evaluación greedy y tiempos de referencia (vuelta media y carrera media) para la fase 4.

**Por comprobar en general**
- Qué hace hoy el botón `L` y cuál es el botón de objeto del mando GC en Mario Kart Wii.
- Qué bit de `wall_collide` es el del muro.
- Dirección del tipo de suelo bajo las ruedas (offroad) y del estado de turbo de seta o estrella.
- Grabar savestates en la cuenta atrás para practicar la salida.
- Direcciones del estado de derrape y del miniturbo (carga y temporizador).
- Direcciones de memoria de la fase 4: giro de CPUs, giro/caída del agente, objeto que lleva, aviso de roja y tiempos de vuelta.
- Que `RaceCompletion` y `currentLap` no saltan al cambiar de vuelta ni en respawns.
