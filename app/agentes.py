"""Agentes especialistas.

Agente = modelo + instrucciones (system prompt) + herramientas.
create_agent monta el bucle: pensar -> usar herramienta -> leer resultado -> responder.
"""
import sys
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import RAIZ
from app.herramientas import HERRAMIENTAS_CALCULO


def crear_cliente_mcp() -> MultiServerMCPClient:
    """Cliente MCP que sabe arrancar nuestro servidor FastMCP como proceso (stdio)."""
    return MultiServerMCPClient(
        {
            "normativa_rrhh": {
                "transport": "stdio",
                "command": sys.executable,  # el mismo Python que ejecuta este programa
                "args": ["-m", "app.servidor_mcp"],
                "cwd": str(RAIZ),
            }
        }
    )


async def cargar_herramientas_mcp() -> list:
    """Arranca el servidor MCP y convierte sus herramientas al formato LangChain."""
    return await crear_cliente_mcp().get_tools()


async def crear_especialistas(modelo, herramientas_mcp=None, respaldos=None) -> dict:
    """Devuelve un diccionario {nombre: agente}."""
    # Si el modelo principal falla (p. ej. límite 429), el agente reintenta con los de respaldo
    middleware = [ModelFallbackMiddleware(*respaldos)] if respaldos else []
    if herramientas_mcp is None:
        herramientas_mcp = await cargar_herramientas_mcp()

    documentalista = create_agent(
        modelo,
        tools=herramientas_mcp,  # buscar_normativa, que llega desde el servidor MCP
        system_prompt="Eres el documentalista del departamento de RRHH de Lumen Analytics. "
        "Busca SIEMPRE con tu herramienta (puedes hacer varias búsquedas) y responde solo con lo "
        "que digan los documentos, copiando las cifras exactas y citando el fichero de la fuente. "
        "Si no está en los documentos, dilo claramente. Sé breve: como mucho 8 líneas, "
        "sin tablas, solo los datos que te piden, en frases completas que digan a qué se "
        "refiere cada cifra (p. ej. «El permiso por matrimonio es de 15 días naturales»). NUNCA hagas cuentas ni apliques las reglas "
        "al caso concreto: eso lo hace la calculadora. Tú solo das las reglas y cifras.",
        name="documentalista",
        middleware=middleware,
    )
    calculadora = create_agent(
        modelo,
        tools=HERRAMIENTAS_CALCULO,
        system_prompt=f"Eres la calculadora de RRHH (vacaciones, días laborables, salario, "
        f"antigüedad y dietas). Hoy es {date.today():%Y-%m-%d}. Haz las cuentas SIEMPRE con tus "
        "herramientas, usando los datos y las reglas que te den en el encargo, y explica el "
        "resultado en una o dos frases. NUNCA rehagas ni corrijas las cuentas a mano: da el "
        "resultado de la herramienta tal cual. Para el sueldo neto: primero "
        "salario_con_antiguedad y después salario_neto con el bruto que te devuelva.",
        name="calculadora",
        middleware=middleware,
    )
    return {"documentalista": documentalista, "calculadora": calculadora}
