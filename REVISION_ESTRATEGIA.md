# Revisión a fondo de ESTRATEGIA.md

Fecha: 26/11/2026. Juego: Mario Kart Wii PAL (RMCP01), Luigi Circuit, 150cc, CPUs difíciles.

**Cómo leer las marcas**
- ✅ **Confirmado**: lo he comprobado yo, o en los *savestates* del repo (he leído su memoria), o en el código del propio juego (lo he desensamblado), o lo dicen dos fuentes independientes.
- 🟡 **Documentado**: lo dice una fuente pública seria, pero no lo he visto funcionar en movimiento.
- 🔴 **Inferido**: lo deduzco yo. Hay que comprobarlo en Dolphin antes de fiarse.

Fuentes: [Kinoko](https://github.com/vabold/Kinoko) (reimplementación del motor de física a partir del juego descompilado, con direcciones `@addr`), [mkw-structures](https://github.com/SeekyCt/mkw-structures) (estructuras con direcciones PAL), [Pulsar](https://github.com/MelgMKW/Pulsar) (cabeceras del juego con offsets), [mkw-sp](https://github.com/mkw-sp/mkw-sp), [decomp de riidefi](https://github.com/riidefi/mkw) y [ludo.guide](https://www.ludo.guide/guide/mario-kart-wii/gamecube-controller) para los controles. La wiki de Tockdom no estaba accesible desde mi entorno.

---

## 0. Lo más importante, en 8 puntos

1. **Las direcciones necesarias existen todas**, incluida la de quién lanzó el objeto que golpea y el objetivo de cada concha roja. Están en la tabla del apartado 1.
2. **Choque con muro:** usar `bitfield0` del estado del kart. `0x40` indica que está tocando muro y `0x4000` se activa solo en el primer frame del choque, que es justo el «flanco» que queréis. El `wall_collide` actual también vale: es su bit `0x2`.
3. **Bonus por vuelta: usar `maxLap`, no `currentLap`.** `currentLap` baja si cruzas la meta marcha atrás y vuelve a subir al cruzarla de nuevo. Con `currentLap` el agente podría cobrar el +2 en bucle.
4. **`countdownTimer` del script no es una cuenta atrás.** Es un contador de frames de carrera. Para saber si ha empezado la carrera hay que usar `stage == 2`.
5. **El agente va en moto** (Funky Kong con Bowser Bike/Flame Runner, derrape manual). `Up` es el **caballito**, `L` es **usar objeto** y `R` es derrapar. Las 40 acciones actuales **no permiten lanzar hacia atrás**, porque nunca mueven el stick en vertical.
6. **Los 8 savestates del repo son pobres:** todos están en la **vuelta 1**, el agente va **12º en 6 de 8** y en el último lleva una estrella. Con eso el agente memoriza. Ver apartado 3.
7. **Escala de recompensas:** el total de las fases 1–3 (~30–45 por carrera) está en la escala del repo original, y eso es bueno. Pero por el descuento (`0.997`), la recompensa de meta casi no se ve desde el inicio de la carrera (pesa un 0,8 %). Además, los adelantamientos asimétricos pueden castigar el «baile» de posiciones de la salida. Ver apartado 2.
8. **Cuánto entrenar:** os propongo un tope de pasos por fase, un punto de revisión intermedio y un protocolo para cuando no avance (apartado 4). Al pasar de fase hay que **vaciar el replay buffer** y **no reiniciar la exploración al 100 %**.

---

## 1. Direcciones de memoria (PAL RMCP01)

### Cómo leer la notación
Uso el mismo formato que `resolve_address(base, [offsets])` de `DolphinScript.py`: se lee el puntero de `base` y se van sumando los offsets, siguiendo un puntero en cada paso salvo en el último. Ejemplo: `0x809C18F8, [0x20, 0x0, 0x0, 0x4, 0x4]`.

**Para otro kart** cambia el segundo offset: `4*i` (0 = agente, 1–11 = CPUs). En los 8 savestates el jugador 0 es el humano y los jugadores 1–11 tienen el bit de CPU. ✅

### Lo que he verificado en los savestates
He descomprimido los 8 savestates del repo (Dolphin 2412, LZ4) y he leído su memoria con las direcciones de abajo. Todas dan valores coherentes. El script está en [`herramientas/leer_savestate.py`](/mnt/project-files/estrategia/herramientas/leer_savestate.py) por si queréis repetirlo con savestates nuevos.

| Savestate | Fase de carrera | `RaceCompletion` | Vuelta | Posición agente | Objeto |
|---|---|---|---|---|---|
| s01 | intro (stage 0) | 0.947 | 0 | 12º | ninguno |
| s02 | carrera | 1.024 | 1 | **5º** | ninguno |
| s03 | carrera | 1.007 | 1 | 12º | ninguno |
| s04 | carrera | 1.201 | 1 | 12º | ninguno |
| s05 | carrera | 1.496 | 1 | 12º | ninguno |
| s06 | carrera | 1.685 | 1 | 12º | ninguno |
| s07 | carrera | 1.626 | 1 | 10º | ninguno |
| s08 | carrera | 1.690 | 1 | 12º | **estrella** |

Configuración leída de la memoria de los savestates: circuito 0x08 (Luigi Circuit), 150cc, CPUs en **difícil**, 3 vueltas, modo VS. ✅

### Tabla de direcciones

**A. Estado del kart** (KartStatus, puntero `+0x4` de KartPointers). Prefijo: `0x809C18F8, [0x20, 4*i, 0x0, 0x4, …]`

| Qué | Dirección | Tipo | Valor / bit | Estado |
|---|---|---|---|---|
| bitfield0 | `[0x20, 4*i, 0x0, 0x4, 0x4]` | u32 | `0x40` tocando muro · `0x20` muro tipo 3 · **`0x4000` primer frame del choque** · `0x10` fuera de pista antes de reaparecer | `0x40`/`0x20` ✅ (3 fuentes) · `0x4000` 🟡 (solo Kinoko) |
| bitfield1 | `[0x20, 4*i, 0x0, 0x4, 0x8]` | u32 | **`0x1` golpeado por objeto/obstáculo** · `0x2` primer frame de reaparición · `0x80000000` con estrella | 🟡 (mkw-structures + Pulsar coinciden) |
| bitfield2 | `[0x20, 4*i, 0x0, 0x4, 0xC]` | u32 | `0x80` electrocutado (rayo) · `0x10000` aplastado | 🟡 |
| bitfield4 | `[0x20, 4*i, 0x0, 0x4, 0x14]` | u32 | `0x1` CPU · `0x10` derrape automático | ✅ (savestates: agente `0x2`, manual) |

**B. Derribo/giro de cada kart** (Kart::Damage, puntero `+0x2C`)

| Qué | Dirección | Tipo | Valor | Estado |
|---|---|---|---|---|
| Daño actual | `0x809C18F8, [0x20, 4*i, 0x0, 0x2C, 0x1C]` | u32 | `0xFFFFFFFF` = sin daño. Si no: 0 plátano, 2 concha/caja falsa, 3 estrella, 7 explosión (bob-omb/azul), 10 rayo, 17 nube… | 🟡 Pulsar. ✅ los 12 karts leen `0xFFFFFFFF` en los savestates. 🔴 Falta ver que cambia al ser golpeado. |

Recomendación: para «el kart empieza a girar o cae», usar el **flanco de `daño != 0xFFFFFFFF`**, y como respaldo el bit `0x1` de bitfield1. Es el mismo método para el agente (-0.3) y para las CPUs (+0.3).

**C. Objetos del agente** (Item::Manager en `0x809C3618`. Cada jugador ocupa `0x248` bytes)

| Qué | Dirección | Tipo | Estado |
|---|---|---|---|
| Objeto que lleva | `0x809C3618, [0x14, 0x248*i + 0x8C]` | s32 (ID) | ✅ s08: agente = 9 (estrella). s06: CPU 1 = 5 (triple seta) |
| Cantidad | `0x809C3618, [0x14, 0x248*i + 0x90]` | u32 | ✅ (mkw-sp + Pulsar + savestates) |

IDs: 0 verde · 1 roja · 2 plátano · 3 caja falsa · 4 seta · 5 triple seta · 6 bob-omb · 7 azul · 8 rayo · 9 estrella · 10 seta dorada · 11 mega · 12 calamar · 13 POW · 14 nube · 15 bala · 16 triple verde · 17 triple roja · 18 triple plátano · **20 = nada**.

⚠️ Lo que `DolphinScript.py` llama `mushroomCount` es en realidad **la cantidad del objeto que lleve, sea cual sea**, no solo de setas. ✅

**D. Objetos en pista: quién lanzó qué y a quién va la roja**

- Cada tipo de objeto tiene un contenedor: `ItemManager + 0x48 + 0x24*tipo`, con tipo 0 verde, 1 roja, 2 plátano, 7 caja falsa, 9 bob-omb, 5 azul… Dentro del contenedor: `+0x4` puntero a la lista de objetos, `+0x10` cuántos hay en pista, `+0x1C` capacidad. 🟡 (Pulsar). ✅ La lista existe y tiene datos con sentido en los savestates.
- En cada objeto: **`+0x6C` = quién lo lanzó** (id 0–11) y **`+0x6D` = con quién chocó** (12 = con nadie). 🟡 (Pulsar). ✅ En s06 hay un plátano de la CPU 7 con choque registrado con la CPU 3.
- **Objetivo de una concha roja:** `objetivo = read_u32(obj + 0x280)`. Si no es 0, `read_u8(objetivo + 0x18)` es el id del jugador perseguido. ✅ **Lo he sacado desensamblando la función del juego `KouraRed::GetTargetedPlayerId` (0x807AB894)** dentro del savestate. Las conchas azules usan lo mismo.

👉 **Respuesta a «¿existe registro de quién lanzó el objeto que golpeó?»: sí.** Para el +0.3 hay una opción más precisa que la ventana de 2 s: buscar objetos con `+0x6C == 0` (del agente) cuyo `+0x6D` pase de 12 a un id k de 1 a 11, y confirmarlo con el flanco de daño de la CPU k. 🔴 Detalle a comprobar: en la lista quedan objetos ya destruidos con datos viejos (en s08 aparecen más entradas que «en pista»), así que hay que **detectar el cambio**, no leer el valor sin más.

👉 **Aviso de concha roja (para la observación):** recorrer las rojas (tipo 1) y las azules (tipo 5) y ver si alguna tiene objetivo 0. 🔴 Probablemente una roja que todavía se lleva detrás aún no tiene objetivo (puntero 0); es lo deseable, pero hay que comprobarlo.

**E. Carrera** (RaceManager en `0x809BD730`. Jugador i: `[0xC, 4*i, offset]`)

| Qué | Dirección | Tipo | Estado |
|---|---|---|---|
| RaceCompletion | `[0xC, 4*i, 0xC]` | f32 | ✅ |
| **RaceCompletion máximo** (lo calcula el propio juego) | `[0xC, 4*i, 0x10]` | f32 | 🟡 (3 fuentes). ✅ coincide con el actual en los 8 savestates. 🔴 Comprobar que no baja al ir marcha atrás. |
| Posición (1–12) | `[0xC, 4*i, 0x20]` | u8 | ✅ coincide con la que usa el script |
| currentLap | `[0xC, 4*i, 0x24]` | u16 | ✅ |
| **maxLap** | `[0xC, 4*i, 0x26]` | u8 | ✅ |
| Flags | `[0xC, 4*i, 0x38]` | u32 | `0x4` = **va en sentido contrario**. 🟡 |
| Tiempos de paso por meta | `p = read_u32([0xC, 4*i, 0x3C])`, vuelta k en `p + 0xC*k` → min `+0x4` (u16), s `+0x6` (u8), ms `+0x8` (u16) | Timer | 🟡. Son **acumulados**: tiempo de la vuelta k = paso k − paso k−1 |
| Tiempo final | puntero en `[0xC, 4*i, 0x40]`, mismo formato | Timer | 🟡 |
| Frames de carrera | `0x809BD730, [0x20]` | u32 | ✅ (es lo que el script lee como `countdownTimer`, en su mitad baja) |
| **stage** | `0x809BD730, [0x28]` | u32 | 0 intro · 1 cuenta atrás · **2 carrera** · 3 acabando (1 frame) · 4 acabada. ✅ s01 = 0, resto = 2 |

**Tiempo de vuelta, forma sencilla (recomendada):** guardar `frames de carrera` cada vez que `maxLap` sube. La resta entre dos subidas es la vuelta en frames (÷60 = segundos). No hace falta leer los Timer. 🔴 (es una deducción, pero solo usa datos ✅).

### ¿Saltan `RaceCompletion` y `currentLap`?
Según el código de vueltas descompilado (Kinoko, funciones del juego 0x80535304 / 0x80534DF8):
- En la salida estás **detrás de la meta**: `currentLap = 0` y `RaceCompletion ≈ 0.95`. Al cruzar sube a 1.0 sin saltos. ✅ (s01: 0.947, vuelta 0).
- **Cruzar la meta marcha atrás resta una vuelta** (`currentLap` y `RaceCompletion` bajan ~1). Al volver a cruzarla, vuelven a subir. **`maxLap` no baja nunca** y los tiempos solo se apuntan al superar `maxLap`. 🟡 → **Usad `maxLap` (o el máximo de RaceCompletion) para el bonus de vuelta.**
- **Reaparición:** mientras cae, el juego no actualiza `RaceCompletion`, que se queda congelado. Al reaparecer se recalcula desde el punto de reaparición, normalmente un poco más atrás: baja un poco y no da ningún salto hacia delante. 🟡 «Progreso a máximo» ya lo cubre. Recordad que durante la caída la penalización de «no avanzar» sigue sumando.
- `RaceCompletion` está limitado a `vuelta + 0.99999` hasta que cruzas la meta. 🟡

### Choque con muro: qué bit usar
- `wall_collide` del script es la colisión **de la carrocería** (`CollisionData.types`). Su bit **`0x2` = muro** (`0x1` suelo, `0x4` muro invisible, `0x40` muro tipo 3). 🟡. Solo mira la carrocería, no las ruedas.
- **Mejor opción:** `bitfield0` (dirección en la tabla A). Usad `0x40 | 0x20` para «tocando muro» y **`0x4000` como flanco ya hecho por el juego**. Si no os fiáis del `0x4000`, cread vuestro propio flanco con `0x60`.
- El script calcula la reward **en cada frame**, no cada 4, así que un bit que dura 1 frame no se pierde. ✅ (revisado en el bucle principal).

### Botones y acciones
- **L = usar objeto**, R = derrapar (en manual; en automático R también usa objeto), **D-pad Up = truco / caballito (solo motos)**. Fuente: [ludo.guide](https://www.ludo.guide/guide/mario-kart-wii/gamecube-controller). Los savestates confirman **moto y derrape manual**. ✅
- Lanzar hacia atrás = **stick abajo + objeto** ([ludo.guide](https://www.ludo.guide/guide/mario-kart-wii/throwing-items)). El código actual **nunca toca `StickY`**, así que **no existe esa acción**. ✅
- **Conclusión para la «decisión transversal» de ESTRATEGIA.md:** no hace falta pasar a 80 acciones, porque `L` ya es el botón de objeto. Basta con **añadir 5 acciones al final (índices 40–44)**: los 5 valores de stickX, `L = True`, `StickY = abajo`, `R = Up = False`. Quedan 45 acciones y los índices 0–39 no cambian. Hay que hacerlo **desde la fase 1**. 🔴 Comprobad en Dolphin qué signo de `StickY` es abajo.
- Ojo: en moto, `Up` hace caballito. Da velocidad en recta, pero impide girar bien y te tiran fácil. La mitad de las acciones lo pulsan, así que al principio el agente hará muchos caballitos. No es grave, pero conviene saberlo al ver vídeos.
- 🔴 Mantener `L` pulsado lleva el plátano o la concha detrás, y soltarlo lo lanza (mecánica conocida del juego; no lo he visto en las fuentes leídas). Como en las acciones `L` cambia casi en cada paso, el agente gastará los objetos enseguida durante las fases 1–3. No pasa nada.

---

## 2. Escala de recompensas

**Datos de partida** (medidos en los savestates): una vuelta del agente ronda los **~2000 frames (~33 s)**. Entre s03 y s05, avanza 0.49 vueltas en 957 frames. Una carrera completa son **~6400 frames ≈ 1600 pasos** (1 paso = 4 frames).
**Descuento:** `0.997` por paso. El horizonte efectivo es ~333 pasos ≈ **22 s ≈ 2/3 de vuelta**.

### Suma típica por carrera (agente que acaba la carrera)

| Término | F1 | F2 | F3 | F4 |
|---|---|---|---|---|
| Progreso a máximo (k=10, de 0.95 a 4.0) | **+30.5** | +30.5 | +30.5 | +30.5 |
| No avanzar (−0.001/frame, ~5 % de frames) | −0.3 | −0.3 | −0.3 | −0.3 |
| Muro (−0.1 por flanco; 10/vuelta al principio, 2/vuelta al final) | −3 → −0.6 | −0.6 | −0.6 | −0.6 |
| Bonus vuelta (+2 × 3) | – | +6 | +6 | +6 |
| Meta (13−pos)/2 | – | +0.5 … +6 | +0.5 … +6 | +0.5 … +6 |
| Bonus 1º | – | – | +4 | +4 |
| Adelantamientos (de 12º a 1º, neto +11) | – | – | +3.3 − 0.2 × «bailes» | igual |
| Tiempo (vuelta + total) | – | – | – | ±2–4 (a definir) |
| Golpear / ser golpeado (±0.3) | – | – | – | ±1 |
| **Total aprox.** | **~30** | **~37–42** | **~38–53** | **~40–57** |

El repo original da ~30 + meta, así que **la escala es la misma que la que ya funciona con BTR**. Esto importa porque BTR usa Munchausen con temperatura 0.03, que depende de la escala de la Q. ✅ Bien elegido.

### Desequilibrios que veo

1. **La meta casi no se ve desde lejos (el más importante).** Desde la salida, una recompensa que llega 1600 pasos después pesa `0.997^1600 ≈ 0.8 %`. Desde el inicio de la vuelta 3 pesa ~22 %. Así que el +10 del 1º y el +5.5 del 2º **solo guían la última vuelta**. Para ganar hace falta ir delante durante toda la carrera, y eso lo enseñan los adelantamientos (densos), no la meta. **Recomendación:** no subir el bonus de meta, porque no serviría de nada, y fiarlo todo a los adelantamientos en la fase 3. 🔴 (cálculo propio)
2. **«Bailes» de posición en la salida.** Con 12 karts juntos, la posición calculada cambia muchas veces por segundo. Cada ida y vuelta cuesta −0.2 (−0.5 + 0.3). Con 20 bailes, −4: **lo mismo que el bonus por ganar**, y sin culpa del agente. **Recomendación:** contar un cambio de puesto solo si se mantiene **≥ 30 frames (0.5 s)**. Alternativa: +0.3 solo al **batir tu mejor posición** de la carrera y −0.5 solo si pierdes un puesto de forma estable.
3. **Muro débil y solo por flanco.** −0.1 equivale a ~5 pasos de progreso (~0.3 s), y un golpe real cuesta más tiempo que eso. El progreso ya castiga el choque por sí solo. Además, rozar el muro de forma continua solo se cobra una vez. **Recomendación:** subir a **−0.3** o añadir **−0.002/frame mientras toca muro** (`0x40`). Así rozar sale caro sin dominar al progreso.
4. **El bonus de vuelta (+2) repite el progreso** (+10 por vuelta). No hace daño, pero no aporta mucho. Si se mantiene, **disparadlo con `maxLap`** (ver apartado 1).
5. **Atasco:** −0.7 (acumulado) − 1 (timeout) = −1.7. En 700 frames conduciendo bien se ganan ~+3.5. Está bien equilibrado ✅. Pero hay que **poner el contador del timeout a cero y no penalizar mientras `stage != 2`**: el savestate s01 empieza en la intro, y la intro y la cuenta atrás no deben contar.
6. **Ser golpeado (−0.3)** es pequeño frente a su coste real (~2–3 s, ≈ −0.7 de progreso, que ya se pierde solo). Está bien así: el castigo extra solo empuja a esquivar.
7. **Fase 4, escala del tiempo:** propongo `r_vuelta = clip(0.5 × (T_ref − T_vuelta en s), −1, +2)` y `r_total = clip(0.25 × (T_ref_total − T_total), −2, +4)`. Así, 2 s mejor por vuelta = +1, del orden del bonus de vuelta. Recortad (clip) para que una vuelta rarísima no dispare la Q. 🔴

---

## 3. Variedad de salidas (para que no memorice)

**Problema** ✅: Dolphin es determinista. El mismo savestate con las mismas acciones da exactamente la misma carrera. Hoy hay 8 savestates, todos en la vuelta 1, con el mismo personaje, las mismas CPUs y la misma semilla. Además 6 de 8 empiezan en 12º.

**Recomendaciones**, de más fácil a más trabajosa:

1. **Arranques con pasos aleatorios** (lo típico en Atari): tras cargar el savestate, ejecutar entre **0 y 60 frames de acciones al azar** antes de entregar el control. Rompe el determinismo y la memorización casi gratis. Se cambia en `reset()`.
2. **Grabar más savestates.** Con el script de lectura podéis comprobar cada uno. Objetivo: ~30, repartidos así:
   - **Por vuelta:** ~1/3 en la vuelta 1, 1/3 en la vuelta 2 y 1/3 en la vuelta 3 (`RaceCompletion` 2.0–2.9 y 3.0–3.8). Hoy no hay ninguno en las vueltas 2 y 3, así que la fase 2 no puede practicar el final sin correr toda la carrera.
   - **Por posición:** algunos en 1º–3º (para aprender a **defender** el puesto), 4º–8º y 9º–12º.
   - **Por objeto:** sin objeto, con plátano, con concha y con triples (para la fase 4).
   - **Varias salidas desde parado** (stage 0/1), grabadas en carreras distintas para que cambie la semilla.
3. **Reparto por fase:** F1, sobre todo vuelta 1 y alguna vuelta 2. F2, las tres vueltas por igual. F3, con más peso en salidas atrasadas y cerca de la meta. F4, con objetos.
4. **Guardar 3–4 savestates solo para evaluar** (que no se usen nunca en entrenamiento). Si en ellos gana mucho menos que en los de entrenamiento, está memorizando.
5. 🔴 Opcional y más arriesgado: cambiar la semilla aleatoria de la carrera escribiendo memoria tras cargar el savestate. No lo recomiendo de momento: los puntos 1 y 2 bastan.

---

## 4. Cuánto entrenar

**Referencias del repo** ✅: los primeros 200k pasos son aleatorios. La exploración baja de 1.0 a 0.01 en 2M pasos. Según el README, la mejora se ve a los 2–5M pasos y en una RTX 4090 tarda ~12 h en acabar carreras de forma constante. `BTR.py` imprime los fps: medidlos el primer día para pasar pasos a horas en vuestra GPU.

| Fase | Revisión (si no hay mejora clara, parar y diagnosticar) | Tope duro | Qué mirar en la revisión |
|---|---|---|---|
| F1 | 5M pasos | 10M | RaceCompletion máximo medio por episodio subiendo; % de timeouts bajando |
| F2 | +5M desde el warm start | +15M | % de carreras terminadas; duración media de episodio |
| F3 | +10M | +30M | posición media en meta; % de victorias en los savestates de evaluación |
| F4 | +10M | +30M | tiempo medio de carrera; % de victorias (nunca < 80 %) |

🔴 Son estimaciones mías, calibradas con el README. Ajustadlas cuando tengáis la primera curva.

**Al pasar de fase (warm start):**
- **Vaciar el replay buffer.** Las transiciones viejas llevan la reward de la fase anterior y confunden a la red.
- **No reiniciar la exploración al 100 %.** Hoy, al arrancar `BTR.py`, ε vuelve a 1.0 y bajaría en 2M pasos, lo que destrozaría lo aprendido. Usad ε inicial ~0.05–0.1 y `eps_steps` corto (~250k). Los 200k primeros pasos de relleno con acciones al azar también sobran: rellenad con la política cargada.
- Guardar el modelo final de cada fase con un nombre claro. Ojo: `save_model` nombra los ficheros con `env_steps // 250000` seguido de «M», y eso no son millones (es cada 250k pasos). ✅
- `--frames` va en frames: los pasos son `frames // 4`. ✅

**Si no avanza al llegar a la revisión**, en este orden:
1. **Ver un vídeo de 2–3 episodios.** La mayoría de fallos se ven a simple vista (choca siempre en la misma curva, se queda en caballito, va marcha atrás…).
2. **Registrar la reward por término** (progreso, muro, atasco, vuelta…) y no solo el total. Si un término domina o nunca se activa, ahí está el fallo.
3. **Comprobar las direcciones**: imprimir en Dolphin el bit de muro, `maxLap` y el daño mientras juegas a mano.
4. **Histograma de acciones**: si una acción supera el 60 % del uso, la red se ha atascado en ella.
5. Si todo eso está bien: bajar `lr` a la mitad y probar otros 2–3M pasos.
6. Si aun así no avanza: **volver al modelo de la fase anterior** y simplificar la fase (quitar el último término añadido).
7. Para la comparación con la reward original del repo, entrenad con **el mismo número de pasos**.

---

## 5. Cambios sugeridos a ESTRATEGIA.md (solo texto, no toco nada)

- Decisión transversal: «`L` ya es el botón de objeto. Añadir 5 acciones con stick abajo + `L` (40 → 45)».
- Fase 1: «Choque con muro = flanco de `bitfield0 & 0x60` (o `0x4000`). Penalización y timeout solo con `stage == 2`». Valorar subir el muro a −0.3 o añadir el término por frame.
- Fase 2: «Bonus de vuelta con `maxLap`, no con `currentLap`».
- Fase 3: «Adelantamientos con histéresis de 30 frames».
- Fase 4: direcciones de daño, objeto, quién lanzó y objetivo de la roja (apartado 1). Fórmulas de tiempo con clip.
- Nueva sección de savestates (apartado 3) y nueva sección de presupuesto de entrenamiento (apartado 4).

Si queréis, lo paso a ESTRATEGIA.md en cuanto me lo digáis.
