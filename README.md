# Lumi · Asistente de RRHH con LangChain + LangGraph + RAG (ChromaDB) + MCP (FastMCP)

Proyecto de la asignatura **Deep Learning** (E2+Analytics 4.1, ICADE · Universidad Pontificia Comillas).

Una **página web** cuyo producto principal es **Lumi**, un chatbot de Recursos Humanos para
**Lumen Analytics S.L.**, una consultora de datos **ficticia**. Los empleados le preguntan por
vacaciones, nóminas, teletrabajo, viajes o permisos, y Lumi responde **basándose en la normativa
interna** (RAG) y **haciendo las cuentas** con herramientas cuando hace falta.

Sigue la arquitectura del manual de clase *«Agentes con LangChain y LangGraph. RAG con ChromaDB y MCP
con FastMCP»* (`Manual_agentes_LangGraph_RAG_ChromaDB_FastMCP.pdf`), que construye un asistente para
una asignatura. Aquí se aplica a otro caso de uso (RRHH) y se le añade una interfaz web.

![Lumi, la web del asistente de RRHH](assets/web_oscuro.png)

**Tecnologías:** Python · LangChain · LangGraph · ChromaDB · FastMCP · fastembed · FastAPI · Groq · HTML/CSS/JS

---

## 1. Qué hace

Un **supervisor** (LangGraph) reparte cada pregunta entre dos agentes especialistas:

| Agente | Qué hace | Herramientas |
|---|---|---|
| **Documentalista** | Busca en la normativa de RRHH con RAG sobre ChromaDB, **a través de un servidor MCP** hecho con FastMCP | `buscar_normativa` (MCP) |
| **Calculadora** | Hace las cuentas de RRHH con las reglas que encuentra el documentalista | `dias_vacaciones`, `dias_laborables`, `salario_con_antiguedad`, `salario_neto`, `importe_dietas` |

Las herramientas de cálculo **no llevan las reglas escritas en el código** (días base, porcentajes,
importes): las reciben como parámetros. Así, igual que en el manual, el cálculo **depende de lo que
diga la normativa**, y el RAG es imprescindible.

**Pregunta de ejemplo que necesita a los dos:** *«Entré el 1 de septiembre de 2026, ¿cuántos días de
vacaciones me tocan este año?»*
1. Supervisor → **documentalista**: busca la regla de vacaciones → 23 días/año, prorrateo por días naturales, redondeo al medio día superior.
2. Supervisor → **calculadora**: `dias_vacaciones("2026-09-01", 2026, 23, 1, 5, 26)` → 23 × 122/365 = 7,69 → **8 días**.
3. Supervisor → FIN → **responder** redacta la respuesta citando `vacaciones_y_permisos.md`.

Otros ejemplos: sueldo neto de un Analista con 7 años (salario base + trienios − IRPF − Seguridad
Social), dietas de un viaje a Lisboa (dieta completa extranjero + media dieta), o si se puede
teletrabajar desde Italia un mes (solo RAG).

## 2. Arquitectura

```mermaid
flowchart TD
    U(["Empleado en la web<br/>web/index.html"]) -->|"POST /api/chat"| API["server.py<br/>FastAPI"]
    API -->|"streaming: un paso del grafo por línea"| U
    API --> S{"Supervisor<br/>LangGraph · salida estructurada"}
    S -->|encargo| D["Documentalista<br/>create_agent"]
    S -->|encargo| C["Calculadora<br/>create_agent + 5 herramientas"]
    D -->|hallazgo| S
    C -->|hallazgo| S
    S -->|FIN| R["Responder<br/>redacta y cita fuentes"]
    R --> API
    D -->|"MCP · stdio"| M["Servidor FastMCP<br/>buscar_normativa"]
    M -->|"búsqueda por similitud"| DB[("ChromaDB<br/>chroma_db/")]
    DOCS["docs/*.md<br/>normativa ficticia"] --> I["ingesta.py<br/>trocea y vectoriza"] --> DB
```

**Flujo del grafo (LangGraph):** `INICIO → supervisor → (documentalista | calculadora) → supervisor → … → responder → FIN`.
Cada especialista vuelve siempre al supervisor, que decide el siguiente paso con una arista condicional.

| Elemento | En este proyecto |
|---|---|
| LLM | **Groq** con `openai/gpt-oss-120b` (plan gratuito). Si llega al límite, pasa al instante a modelos de respaldo (`gpt-oss-20b`, `qwen3.8-27b`), cada uno con su propio cupo. Alternativas: Ollama Cloud u Ollama local · `app/config.py` |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` en local con **fastembed** |
| Troceado | Por apartados Markdown (`##`) y después ≈500 caracteres con 50 de solape |
| Base vectorial | **ChromaDB** persistida en `chroma_db/` |
| Servidor MCP | **FastMCP**, herramienta `buscar_normativa`, transporte `stdio` |
| Cliente MCP | `MultiServerMCPClient` de `langchain-mcp-adapters` |
| Agentes | `create_agent` de LangChain · `app/agentes.py` |
| Orquestación | `StateGraph`: supervisor → especialistas → supervisor → responder · `app/grafo.py` |
| Estado | `messages`, `siguiente`, `tarea`, `hallazgos` (se acumulan con `operator.add`) |
| Backend web | **FastAPI**: abre una sesión MCP al arrancar y emite cada paso del grafo en streaming |
| Frontend | HTML + CSS + JS sin frameworks: muestra en directo qué agente está trabajando |

### Cambios respecto al manual
- **Caso de uso**: RRHH de una empresa ficticia en lugar de una asignatura.
- **Interfaz web** (`server.py` + `web/`) además de la consola (`main.py`).
- **Historial**: la web envía los últimos turnos, así se entienden preguntas de seguimiento.
- **Sesión MCP persistente** en el servidor web: el proceso FastMCP se arranca una sola vez y no en cada búsqueda.
- **Ingesta**: trocea primero por apartados de Markdown y vacía la colección antes de reindexar (no quedan restos de documentos borrados).
- **Fecha de hoy** en los prompts del supervisor y la calculadora, para calcular la antigüedad.
- **Salvaguardas en el grafo**: el supervisor indica en su primera decisión si la pregunta necesita
  un cálculo (`necesita_calculo`); si intenta terminar sin pasar por la calculadora, el grafo la
  llama igualmente. Además, cada especialista actúa como mucho 2 veces (`MAX_POR_AGENTE`).
- **El documentalista no calcula**: solo devuelve reglas y cifras; las cuentas las hace siempre la
  calculadora con sus herramientas (el LLM se equivoca haciendo cuentas a mano).

## 3. Estructura

```
Chatbot/
├── docs/                         # normativa interna inventada (RAG)
│   ├── convenio_y_salario.md
│   ├── vacaciones_y_permisos.md
│   ├── teletrabajo_y_viajes.md
│   └── preguntas_frecuentes.md
├── app/
│   ├── __init__.py
│   ├── config.py                 # rutas, LLM y embeddings
│   ├── ingesta.py                # RAG: documentos -> ChromaDB
│   ├── servidor_mcp.py           # servidor MCP con FastMCP
│   ├── herramientas.py           # 5 herramientas de la calculadora
│   ├── agentes.py                # documentalista y calculadora
│   └── grafo.py                  # orquestación con LangGraph
├── web/
│   ├── index.html                # la página del chatbot
│   ├── styles.css
│   └── app.js
├── assets/                       # capturas para este README
├── server.py                     # API FastAPI + sirve la web
├── main.py                       # probar el grafo desde consola
├── probar_mcp.py                 # probar el servidor MCP solo
├── requirements.txt
├── .env.example                  # copia a .env y pon tu clave
└── README.md
```

## 4. Puesta en marcha

Necesitas Python 3.10 o superior.

```bash
# 1. Entorno e instalación
python -m venv .venv
.venv\Scripts\activate                 # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Modelo de lenguaje: copia .env.example a .env y deja activa UNA opción
copy .env.example .env                 # Windows  (macOS/Linux: cp .env.example .env)
#    Recomendado: Groq -> GROQ_API_KEY=gsk_... (gratis, sin tarjeta) y MODELO=groq:openai/gpt-oss-120b
#    (opcional) MODELOS_RESPALDO=groq:openai/gpt-oss-20b,groq:qwen/qwen3.8-27b
#    Alternativas: Ollama Cloud (necesita saldo) u Ollama local (muy lento sin tarjeta gráfica)

# 3. Ingesta: crea chroma_db/ (la primera vez descarga ~220 MB de embeddings)
python -m app.ingesta

# 4. Pruebas por partes
python probar_mcp.py "¿Cuántos días puedo teletrabajar?"
python main.py "Entré el 1 de septiembre de 2026, ¿cuántos días de vacaciones me tocan?"

# 5. La web
python server.py                       # y abre http://127.0.0.1:8000
```

> **Windows:** arranca la web con `python server.py`, no con `uvicorn --reload`: el modo *reload* usa
> en Windows un bucle de eventos que no puede lanzar el proceso del servidor MCP.
>
> **Consejo:** si la carpeta está en OneDrive, puedes crear el `.venv` fuera (por ejemplo en
> `C:\Users\<tú>\.venvs\chatbot-rrhh`) para que OneDrive no sincronice miles de ficheros.

## 5. La web

- **Pantalla de bienvenida** con cuatro preguntas de ejemplo y **temas rápidos** en la barra lateral.
- **Proceso en directo**: mientras responde se ve cada paso del grafo (Supervisor → Documentalista →
  Calculadora → Respuesta), con el encargo de cada agente y lo que ha encontrado; después se pliega
  en «Ver cómo lo he resuelto».
- El diagrama **«Cómo funciona»** de la barra lateral ilumina el agente que está trabajando.
- **Fuentes** citadas como etiquetas bajo cada respuesta y botón de **copiar**.
- **Modo claro/oscuro**, diseño adaptable a móvil e indicador de estado del backend.

![Modo claro](assets/web_claro.png)

## 6. Problemas frecuentes

| Síntoma | Solución |
|---|---|
| La web dice «Falta …_API_KEY» | Crea `.env` a partir de `.env.example` y reinicia `python server.py` |
| Error 402 «Add usage credits» | La cuenta de Ollama Cloud no tiene saldo: usa Ollama local o Groq |
| Ollama local tarda mucho o se equivoca | Sin tarjeta gráfica cada respuesta tarda minutos y un modelo de 4B no coordina bien a los agentes. Usa Groq |
| Error 404 `model_not_found` en Groq | Groq retira modelos: mira los disponibles en console.groq.com y cambia `MODELO` en `.env` |
| La web dice «No existe chroma_db/» | Ejecuta `python -m app.ingesta` |
| `NotImplementedError` al arrancar en Windows | No uses `uvicorn --reload`; usa `python server.py` |
| `Connection closed` al cargar herramientas MCP | Ejecuta `python -m app.servidor_mcp` a mano para ver el error |
| Error 429 | Límite por minuto del plan gratuito de Groq (8.000 tokens/min por modelo; una pregunta gasta unos 11.000). El asistente cambia solo a los modelos de `MODELOS_RESPALDO`; si fallan todos, espera un minuto |
| Conflicto de versiones de `mcp` | Mantén `fastmcp>=3.0,<4.0` |

## 7. Usar el servidor MCP desde Claude Code (extra)

```bash
claude mcp add --env PYTHONPATH=/ruta/al/proyecto --transport stdio normativa_rrhh \
  -- /ruta/al/proyecto/.venv/bin/python -m app.servidor_mcp
```

---

*Lumen Analytics S.L., sus normas y sus cifras son inventadas para este proyecto académico.*
