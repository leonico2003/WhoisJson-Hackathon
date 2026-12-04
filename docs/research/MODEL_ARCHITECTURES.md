# Arquitecturas de downscaling para la Cordillera Blanca

El reto consiste en reconstruir humedad relativa (RH), temperatura (T) y viento horizontal (U, V) de WRF en una grilla de **70 × 35** a partir de campos GFS de **17 × 13**. La CNN compacta de una cabeza quedó seleccionada en desarrollo. La CNN oficial adaptada obtuvo el mejor resultado de la reserva de junio. Las propuestas entrenadas prueban cuatro decisiones: qué campo corregir, cuánto contexto espacial usar, qué salidas compartir y cómo incorporar el relieve y el viento. [Datos y geometría](PROJECT_CONTEXT.md) · [Resultados](../DECISION_LOG.md)

## Flujo común de GFS a WRF

~~~mermaid
flowchart TD
    X["GFS en t−2, t−1 y t<br/>4 variables por hora"] --> A["Estandarizar y apilar<br/>12 canales en 17 × 13"]
    H["Hora UTC<br/>seno y coseno"] --> B["14 canales en 17 × 13"]
    A --> B
    B --> C["Encoder GFS<br/>2 convoluciones 3 × 3 + GELU"]
    C --> D["Remapeo bilineal por latitud y longitud<br/>w canales en 70 × 35"]
    D --> E["Concatenación en WRF"]
    Z["DEM normalizado + 8 mapas aprendidos"] --> E
    E --> F["Decodificador de la propuesta<br/>4 correcciones en 70 × 35"]
    X --> R["Base elegida<br/>campo actual y/o climatología de ajuste"]
    F --> P["Base + escala × corrección<br/>70 × 35 × 4"]
    R --> P
~~~

Las ventanas se forman por timestamp UTC dentro de cada partición. Cuando falta $t-1$ o $t-2$, se usa el campo actual para ese retardo. La estandarización de GFS usa media y desviación por variable calculadas solo en ajuste. La hora entra como $(\sin(2\pi h/24),\cos(2\pi h/24))$, de modo que las 23 y las 0 horas quedan próximas en la representación. Codificar primero sobre todo GFS conserva contexto alrededor del dominio WRF. [Preparación de ventanas](../../app/windowing.py) · [Modelo compartido](../../app/downscaling.py)

Para cada centro WRF se transforma la coordenada al eje normalizado de GFS. En latitud, $g_y=2(\phi-\phi_0)/(\phi_{\rm fin}-\phi_0)-1$, y se procede del mismo modo en longitud. El signo del denominador respeta la orientación almacenada de cada eje. Si $a,b\in[0,1]$ son las fracciones dentro de una celda GFS, el operador interpolante es

$$
I(F)=(1-a)(1-b)F_{00}+a(1-b)F_{10}+(1-a)bF_{01}+abF_{11}.
$$

Se aplica a las características del encoder y, cuando corresponde, al campo base. El DEM aporta altura local y los ocho mapas aprendidos permiten ajustes dependientes de la celda en este dominio fijo. Carhuancho et al. motivan combinar historia atmosférica y elevación en los Andes. DeepSD ofrece un antecedente para inyectar información fina durante la reconstrucción. Aquí se eligieron tres horas apiladas y fusión por concatenación como controles simples para medir cambios por separado. [Carhuancho et al.](https://doi.org/10.1016/j.aiig.2025.100143) · [Vandal et al., DeepSD](https://arxiv.org/abs/1703.03126) · [Diseño local](ANDESNET_ARCHITECTURE.md)

## CNN oficial y CNN compacta con cuatro bases

~~~mermaid
flowchart TD
    I["Características WRF + relieve + mapas"] --> O["Oficial adaptada<br/>73 → 64 → 64 → 4 canales"]
    I --> C["Compacta de una cabeza<br/>41 → 32 → 32 → 4 canales"]
    O --> A["Sumar corrección a climatología WRF"]
    C --> B["Sumar corrección a una de cuatro bases"]
    B --> B1["Climatología WRF"]
    B --> B2["Climatología WRF + anomalía GFS"]
    B --> B3["GFS interpolado"]
    B --> B4["Media WRF por variable"]
~~~

En ambas CNN, las dos capas ocultas del decodificador son convoluciones $3\times3$ con GELU y la salida es una proyección lineal $1\times1$. El encoder tiene el mismo ancho $w$ que el decodificador. La oficial adaptada usa $w=64$, conserva la inicialización del starter y tiene **143 956 parámetros**. La compacta usa $w=32$, tiene **54 132 parámetros** y arranca con la última capa en cero en las comparaciones de bases.

Sea $X_t$ el campo GFS actual, $C_h^X,C_h^Y$ las climatologías horarias por celda estimadas en ajuste y $s_c$ el RMSE de la climatología WRF sobre el ajuste para el canal $c$. El pronóstico es $\widehat Y_{tpc}=B_{tpc}+s_c\,r_{\theta,tpc}$, donde $r_\theta$ es la salida de la red. La inicialización a cero hace que la primera predicción de la compacta recupere exactamente $B$.

| Base $B_t$ | Hipótesis que se sometió a prueba | Score local de junio, semilla 0 |
|---|---|---:|
| $C_h^Y$ | La red aprende toda la anomalía respecto al ciclo horario WRF. | 0,3530 |
| $C_h^Y+I(X_t-C_h^X)$ | GFS aporta la desviación meteorológica del día y WRF fija el ciclo local. | **0,3766** |
| $I(X_t)$ | El campo GFS interpolado ofrece una referencia instantánea que la red corrige. | 0,3174 |
| $\bar Y$ | La media WRF por variable centra una predicción directa, sin ciclo horario en la base. | 0,2702 |

Serifi et al. comparan predicción directa con aprendizaje del error de una referencia interpolada. En este reto GFS y WRF comparten las cuatro variables, pero provienen de simulaciones distintas. La base corregida aplica la idea residual a esas condiciones y aprovecha la climatología que también usa la métrica. Sin red, esa base obtuvo **0,2478** en desarrollo, frente a **−0,2315** del GFS bruto. La ablación de ancho fijo mide el efecto de la base. La comparación con la oficial mide el efecto conjunto de ancho, base e inicialización. [Serifi et al.](https://doi.org/10.3389/fclim.2021.656479) · [Comparaciones locales](../DECISION_LOG.md)

## U-Net residual pequeña

~~~mermaid
flowchart TD
    A["Entrada WRF<br/>41 × 70 × 35"] --> B["Conv 3 × 3 + GELU<br/>32 × 70 × 35"]
    B --> C["Reducción bilineal<br/>32 × 35 × 17"]
    C --> D["Conv 3 × 3 + GELU<br/>64 × 35 × 17"]
    D --> E["Ampliación bilineal<br/>64 × 70 × 35"]
    B --> F["Concatenar por canales<br/>96 × 70 × 35"]
    E --> F
    F --> G["Conv 3 × 3 + GELU<br/>32 × 70 × 35"]
    G --> H["Conv 1 × 1<br/>4 correcciones"]
~~~

Si $F=\operatorname{GELU}(K_f*A)$, la rama de contexto calcula $G=I_\uparrow(\operatorname{GELU}(K_g*I_\downarrow(F)))$. La fusión es $r_\theta=K_o*\operatorname{GELU}(K_m*[F,G])$, donde los corchetes indican concatenación. Ambas interpolaciones son bilineales con extremos alineados. El salto de la rama fina conserva rasgos locales cuando se reduce de $70\times35$ a $35\times17$ y se recupera el tamaño exacto al ampliar.

Doury et al. usaron una U-Net para emular temperatura regional. Eso motiva probar si el contexto adicional ayuda cuando el flujo y el relieve en celdas vecinas afectan al patrón local. Una única reducción mantiene una rama a resolución completa y acota el coste en una grilla pequeña. Esta versión de **91 060 parámetros** mejoró el score medio en **+0,00598** en mayo y **+0,00100** en junio, con **3 de 6** victorias emparejadas. En junio bajó el error medio de RH y T, mientras subió el de U y V. [Doury et al.](https://doi.org/10.1007/s00382-022-06343-9) · [Implementación](../../proposals/residual_unet/model.py) · [Resultados](../DECISION_LOG.md#e02--u-net-residual-pequeña--28-de-noviembre-de-2026)

## CNN con dos y cuatro cabezas

~~~mermaid
flowchart TD
    A["Entrada WRF<br/>41 × 70 × 35"] --> B["Primera Conv 3 × 3 + GELU<br/>32 características compartidas"]
    B --> C["Segunda Conv 3 × 3 + GELU<br/>32 filtros, cada uno lee todo el tronco"]
    C --> O["1 cabeza<br/>32 → RH, T, U, V"]
    C --> D["2 cabezas<br/>16 → RH y T<br/>16 → U y V"]
    C --> E["4 cabezas<br/>8 → RH · 8 → T<br/>8 → U · 8 → V"]
~~~

Sea $H=\operatorname{GELU}(K*F+b)$ la última activación oculta con 32 canales. En la cabeza común, $r=WH+d$ por celda y $W$ tiene $4\times32$ pesos. Con $g$ grupos, cada salida de un grupo usa $r_j=W_jH_j+d_j$, con $32/g$ activaciones y $4/g$ salidas por grupo. La convolución $3\times3$ anterior a la proyección sigue leyendo las 32 características compartidas. Con el MSE por componente, el error de una variable actualiza los filtros ocultos de su grupo y puede llegar al tronco compartido. Los totales son **54 132**, **54 068** y **54 036** parámetros para una, dos y cuatro cabezas, respectivamente.

El ensayo responde a un patrón de E02: la escala adicional benefició unas variables y perjudicó otras. Era razonable conservar la información atmosférica común y probar filtros finales dedicados. Dos cabezas preservan el acoplamiento interno entre U y V. Cuatro cuantifican qué pasa al especializar cada salida. Le Toumelin et al. motivan tratar el viento como magnitud vectorial con errores propios. MTAN ofrece un antecedente de especialización sobre un tronco común en visión, mientras que el mecanismo local es una proyección agrupada. Dos cabezas ganaron **2 de 6** comparaciones y cuatro, **1 de 6**. La ventaja media de dos cabezas en junio vino principalmente de RH y T. [Le Toumelin et al.](https://npg.copernicus.org/articles/31/75/2024/) · [Liu et al., MTAN](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_End-To-End_Multi-Task_Learning_With_Attention_CVPR_2019_paper.html) · [Implementación](../../proposals/grouped_heads/model.py) · [Resultados](../DECISION_LOG.md#cabezas-compartidas-y-especializadas--28-de-noviembre-de-2026)

## Ablaciones de relieve y pérdida de viento

~~~mermaid
flowchart TD
    Z["DEM WRF"] --> A["Elevación normalizada"]
    Z --> B["Pendientes métricas este y norte<br/>2 canales opcionales"]
    A --> C["Concatenar con encoder remapeado<br/>y 8 mapas aprendidos"]
    B --> C
    C --> D["CNN compacta de una cabeza"]
    D --> E["Predicción RH, T, U, V"]
    E --> F["MSE normalizado de 4 canales"]
    E --> G["Rapidez y dirección<br/>pérdida auxiliar opcional"]
    F --> H["Objetivo de entrenamiento"]
    G --> H
~~~

Las pendientes se aproximan por diferencias finitas del DEM $z$, con latitud $\phi$ y longitud $\lambda$ en radianes y radio terrestre $R$. Los dos canales en m/m son $z_E=(R\cos\phi)^{-1}\partial_\lambda z$ y $z_N=R^{-1}\partial_\phi z$. Pasar de 41 a 43 canales en el decodificador agrega 576 pesos. Wind-Topo motiva el ensayo porque inclinación y exposición pueden ayudar a explicar el flujo sobre laderas. Sus etiquetas son de estaciones alpinas, mientras que aquí la referencia es un mapa WRF. [Dujardin y Lehning, Wind-Topo](https://doi.org/10.1002/qj.4265) · [Implementación](../../app/downscaling.py)

Con $\mathbf v=(U,V)$, $\hat{\mathbf v}=(\hat U,\hat V)$, $a=\|\mathbf v\|$, $\hat a=\|\hat{\mathbf v}\|$ y $m=\mathbf 1_{a\ge 1\,\mathrm{m/s}}$, el objetivo auxiliar usado es

$$
L=L_{\rm MSE}+\alpha\left[
\frac{\operatorname{mean}|\hat a-a|}{\sqrt{s_U^2+s_V^2}}+
\frac{\sum m(1-q)}{\max(1,\sum m)}
\right],
\qquad
q=\operatorname{clip}_{[-1,1]}
\left(\frac{\hat{\mathbf v}\cdot\mathbf v}{\max(\hat a,0.1)\max(a,0.1)}\right).
$$

El umbral evita puntuar dirección observada en calmas. El piso de $0,1\,\mathrm{m/s}$ estabiliza el denominador cerca de cero. La motivación viene de pérdidas angulares de viento en montaña y de trabajos con fusión topográfica. La evaluación del reto sigue dependiendo del RMSE separado de U y V, por lo que se comparó el término auxiliar con peso cero. [Le Toumelin et al.](https://npg.copernicus.org/articles/31/75/2024/) · [Ding et al.](https://doi.org/10.1029/2025EA004991) · [Pérdida implementada](../../train/cnn.py#L95)

| Ablación en la compacta | Score medio de junio, tres semillas |
|---|---:|
| Control | 0,37913 |
| Pendientes | 0,37467 |
| Pérdida de viento con $\alpha=0,1$ | 0,38055 |
| Pendientes y pérdida de viento | 0,37489 |

La pérdida auxiliar sola mejoró dos semillas y empeoró una. Las pendientes solas redujeron el score en las tres. Se conservaron DEM y MSE normalizado en la candidata de entrega. [Protocolo factorial](../EXPERIMENTAL_PLAN.md#ablaciones-e06a-y-e07-en-la-cnn-compacta-corregida) · [Resultados de ejemplo](../../runs/dev-wind-s0/results.json)

## Objetivo de entrenamiento y criterio de evaluación

En un lote con $N_b$ pares instante-celda, se usa $L_{\rm MSE}=(4N_b)^{-1}\sum_{i,c}[(\widehat Y_{ic}-Y_{ic})/s_c]^2$. El score local reproduce la forma del evaluador en los instantes de cadencia oficial:

$$
S=1-\frac14\sum_{c\in\{RH,T,U,V\}}
       \frac{\operatorname{RMSE}_c(\widehat Y;E)}
            {\operatorname{RMSE}_c(C_h^Y;E)}.
$$

Se acumulan los errores cuadrados de todo el bloque $E$ antes de sacar cada raíz. Los denominadores de evaluación se obtienen al puntuar la climatología de ajuste en las mismas celdas y horas de $E$. El MSE de entrenamiento promedia cuadrados, mientras que el score promedia cocientes de raíces por canal. Esta diferencia motiva la ablación de RMSE normalizado prevista en el plan. [Formulación completa](MATHEMATICAL_FORMULATION.md) · [Evaluador](../../train/cnn.py#L108)

## Componentes pendientes del diseño AndesNet

ConvLSTM, una rama de relieve con encoder propio y la compuerta que mezcla predicciones directa y residual figuran como hipótesis en el diseño. El antecedente andino orienta el ensayo temporal, la bibliografía de viento sustenta el ensayo topográfico y una compuerta requeriría medir primero si las ramas cometen errores complementarios. Los resultados de esta comparación corresponden a las variantes entrenadas con las particiones temporales del reto. [Diseño y alcance](ANDESNET_ARCHITECTURE.md) · [Literatura y límites de transferencia](LITERATURE_REVIEW.md)

