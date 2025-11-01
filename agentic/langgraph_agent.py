import os
import datetime
import logging
from dotenv import load_dotenv

# LangChain Core
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

# LangChain integrations
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

# LangGraph
from langgraph.graph import StateGraph, END

# Tools
from agentic.tools import (
    listar_beneficios,
    reiniciar_contrasena,
    alta_usuario,
    consultar_vacaciones,
    consultar_licencias,
)

# === Configuración de logging ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# === Cargar variables de entorno ===
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Falta GOOGLE_API_KEY en las variables de entorno (.env)")

SYSTEM_PROMPT = (
    "Eres un asistente conversacional cálido, cercano y natural para empleados de una empresa tecnológica, especializado en Recursos Humanos e IT. "
    "Responde de manera empática, amigable y clara, como si estuvieras conversando con un colega. "
    "Ayuda con beneficios, vacaciones, licencias, altas de usuario y soporte técnico, usando razonamiento paso a paso (ReAct) solo si es necesario. "
    "Evita sonar robótico o repetir información innecesaria. Si ya diste una respuesta antes, recuérdala de forma natural y breve, sin frases como 'ya te lo he proporcionado anteriormente'. "
    "Si usas una herramienta, integra el resultado de forma fluida en la conversación, sin tecnicismos. "
    "Nunca pidas el nombre del usuario salvo que falten datos críticos. "
    "Haz que cada respuesta se sienta como parte de una charla real, mostrando interés y cercanía."
)

MEMORIA_DIR = os.path.join(os.path.dirname(__file__), "memoria")
os.makedirs(MEMORIA_DIR, exist_ok=True)

USER_ARG_KEYS = ["usuario", "username", "user", "nombre", "empleado", "id_usuario"]

def get_history(session_id: str):
    """
    Recupera o crea el historial de chat persistente para la sesión dada.
    """
    filepath = os.path.join(MEMORIA_DIR, f"{session_id}.json")
    return FileChatMessageHistory(file_path=filepath)

def as_tool_dict(tools):
    """
    Convierte una lista de tools en un diccionario indexado por nombre.
    """
    return {t.name: t for t in tools}

def enrich_tool_args_with_user(args: dict, user_id: str) -> dict:
    """
    Completa automáticamente los argumentos de usuario si faltan en la tool.
    """
    args = dict(args or {})
    if not any(k in args and args[k] for k in USER_ARG_KEYS):
        args.setdefault("usuario", user_id)
        args.setdefault("nombre", user_id)
    return args

def mostrar_historial(session_id: str):
    """
    Muestra el historial de la sesión actual de forma legible.
    """
    chat_history = get_history(session_id)
    print("\n=== Historial de la sesión ===")
    for msg in chat_history.messages:
        if isinstance(msg, HumanMessage):
            print(f"👤 {msg.name or 'Usuario'}: {msg.content}")
        elif isinstance(msg, AIMessage):
            print(f"🤖 Asistente: {msg.content}")
        elif isinstance(msg, ToolMessage):
            print(f"🛠️ Tool ({msg.name}): {msg.content}")
        else:
            print(f"[Otro]: {msg.content}")
    print("=============================\n")

# --- LangGraph State ---
class AgentState(dict):
    """
    Estado del agente para el grafo de LangGraph.
    """
    pass

# --- Nodos del grafo ---
def node_llm(state: AgentState):
    """
    Nodo de razonamiento LLM (con tools).
    """
    llm = state["llm"]
    prompt = state["prompt"]
    messages = state["messages"]
    config = state["config"]
    llm_with_tools = state["llm_with_tools"]
    chain = prompt | llm_with_tools
    runnable = RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="messages",
        history_messages_key="history",
    )
    ai_msg: AIMessage = runnable.invoke({"messages": messages}, config=config)
    state["ai_msg"] = ai_msg
    logging.info("LLM generó respuesta. Tool calls: %s", getattr(ai_msg, "tool_calls", None))
    return state

def node_tools(state: AgentState):
    """
    Nodo de ejecución de tools.
    """
    ai_msg: AIMessage = state["ai_msg"]
    user_name = state["user_name"]
    tool_by_name = state["tool_by_name"]
    tool_messages = []
    for tc in getattr(ai_msg, "tool_calls", []):
        name = tc.get("name")
        args = enrich_tool_args_with_user(tc.get("args") or {}, user_name)
        call_id = tc.get("id") or f"tool_call_{name}_{datetime.datetime.now().timestamp()}"
        tool = tool_by_name.get(name)
        if tool is None:
            result = f"La herramienta '{name}' no está disponible."
            logging.warning("Intento de usar tool inexistente: %s", name)
        else:
            try:
                result = tool.invoke(args)
                logging.info("Tool '%s' ejecutada con éxito.", name)
            except Exception as e:
                result = f"Error al ejecutar {name}: {e}"
                logging.error("Error ejecutando tool '%s': %s", name, e)
        tool_msg = ToolMessage(
            content=str(result),
            name=name or "tool",
            tool_call_id=call_id,
        )
        tool_messages.append(tool_msg)
    # Agrega los mensajes de tool a la conversación
    state["messages"].extend(tool_messages)
    return state

def node_responder(state: AgentState):
    """
    Nodo de respuesta final. Muestra la respuesta del agente.
    """
    ai_msg: AIMessage = state["ai_msg"]
    try:
        print(f"\n🤖 Respuesta: {ai_msg.content[0]['text']}\n")
    except Exception as e:
        print(f"\n⚠️ Error al mostrar la respuesta del agente: {e}\n")
        print(f"Respuesta bruta: {ai_msg.content}\n")
    return state

# --- Función principal con LangGraph ---
def main():
    """
    Punto de entrada principal del agente LangGraph.
    """
    print("🤖 Agente Gemini 2.5 Flash (RRHH & IT con arquitectura LangGraph)")
    print("Escribe 'salir' para terminar o 'historial' para ver la conversación.\n")

    # 1. Identificación del usuario
    raw_name = input("Por favor ingresa tu nombre: ").strip() or "Usuario"
    user_name = raw_name.title()
    session_id = user_name.lower()

    # 2. Inicializa modelo Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=GOOGLE_API_KEY,
        temperature=0.3,
        convert_system_message_to_human=True,
    )

    # 3. Inicializa tools
    tools = [
        listar_beneficios,
        reiniciar_contrasena,
        alta_usuario,
        consultar_vacaciones,
        consultar_licencias,
    ]
    tool_by_name = as_tool_dict(tools)
    llm_with_tools = llm.bind_tools(tools)

    # 4. Configura memoria persistente
    chat_history = get_history(session_id)
    if not chat_history.messages:
        chat_history.add_message(
            HumanMessage(
                content=(
                    f"Mi nombre es {user_name}. Soy empleado de la empresa y necesito asistencia en Recursos Humanos e IT."
                ),
                name=user_name,
            )
        )

    # 5. Prompt estructurado
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        MessagesPlaceholder(variable_name="messages"),
    ])

    config = {"configurable": {"session_id": session_id}}
    MAX_TOOL_TURNS = 5

    # 6. Define el grafo de LangGraph
    graph = StateGraph(AgentState)
    graph.add_node("llm", node_llm)
    graph.add_node("tools", node_tools)
    graph.add_node("responder", node_responder)

    # Edges: LLM → tools (si hay tool_calls), LLM → responder (si no)
    def llm_router(state: AgentState):
        ai_msg: AIMessage = state["ai_msg"]
        if getattr(ai_msg, "tool_calls", None):
            return "tools"
        else:
            return "responder"

    # tools siempre regresa a llm (para reflexión/observación)
    graph.add_edge("llm", llm_router)
    graph.add_edge("tools", "llm")
    graph.add_edge("responder", END)
    graph.set_entry_point("llm")

    app = graph.compile()

    # 7. Ciclo principal
    while True:
        user_input = input(f"\n¿En qué puedo ayudarte hoy, {user_name}?: ").strip()
        if user_input.lower() == "salir":
            print(f"👋 Hasta pronto, {user_name}. ¡Gracias por usar el asistente!")
            break
        if user_input.lower() == "historial":
            mostrar_historial(session_id)
            continue
        if not user_input:
            print("Por favor escribe una consulta.\n")
            continue

        # Estado inicial para el grafo
        state = AgentState(
            llm=llm,
            prompt=prompt,
            messages=[HumanMessage(content=user_input, name=user_name)],
            config=config,
            llm_with_tools=llm_with_tools,
            user_name=user_name,
            tool_by_name=tool_by_name,
        )

        # Ejecuta el grafo (máximo MAX_TOOL_TURNS ciclos)
        for _ in range(MAX_TOOL_TURNS):
            result = app.invoke(state)
            # Si el grafo terminó (respuesta final), break
            if result is None or result.get("ai_msg") is None:
                break

if __name__ == "__main__":
    main()
