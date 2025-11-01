# Proyecto LangChain Agentic RRHH & IT

Este proyecto contiene herramientas y utilidades para la gestión de RRHH/IT utilizando LangChain, LangGraph y Google Generative AI.

## Dependencias principales

- [LangChain](https://python.langchain.com/)
- [LangChain Core](https://python.langchain.com/docs/modules/core)
- [LangChain Community](https://python.langchain.com/docs/integrations/community)
- [LangChain Google GenAI](https://python.langchain.com/docs/integrations/providers/google_genai)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [python-dotenv](https://pypi.org/project/python-dotenv/)

Todas las dependencias necesarias están listadas en `requirements.txt`.

## Requisitos

- Python 3.8 o superior
- pip

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/tu_usuario/tu_repositorio.git
   cd tu_repositorio
   ```

2. (Opcional) Crea y activa un entorno virtual:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

4. Configura las variables de entorno en un archivo `.env`. Debes agregar tu API token de Gemini (Google Generative AI) en la variable correspondiente, por ejemplo:
   ```
   GEMINI_API_KEY=tu_api_token_aqui
   ```

## Ejecución

Para iniciar el proyecto, ejecuta el script principal:

```bash
python3 -m agentic.index
```

Este comando inicializa el agente principal, cargando las herramientas personalizadas y la integración con Google Generative AI para tareas de RRHH/IT.

## Estructura del proyecto

- `agentic/index.py`: Script principal del proyecto, punto de entrada del agente.
- `agentic/langgraph_agent.py`: Lógica del agente basada en LangGraph.
- `agentic/tools.py`: Herramientas y utilidades personalizadas.
- `agentic/memoria/`: Archivos de memoria y datos.
- `.env`: Variables de entorno (no incluido por seguridad).

## Notas

- Asegúrate de tener configurado el API token de Gemini (Google Generative AI) en tu archivo `.env` bajo la variable `GEMINI_API_KEY`.
- Si agregas nuevas dependencias, recuerda actualizar `requirements.txt` y esta documentación si es necesario.
- Para más información sobre LangChain y LangGraph, consulta la documentación oficial de cada proyecto.

---
