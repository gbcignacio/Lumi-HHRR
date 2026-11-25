"""Prueba el servidor MCP sin agentes ni LLM: lista sus herramientas y llama a una.

Uso:
    python probar_mcp.py "¿Cuántos días puedo teletrabajar?"
"""
import asyncio
import sys

from fastmcp import Client

from app.servidor_mcp import servidor


async def main() -> None:
    consulta = " ".join(sys.argv[1:]) or "días de vacaciones"
    # Client(servidor) conecta con el servidor en memoria, sin lanzar otro proceso
    async with Client(servidor) as cliente:
        herramientas = await cliente.list_tools()
        print("Herramientas:", [h.name for h in herramientas])
        resultado = await cliente.call_tool("buscar_normativa", {"consulta": consulta})
        print(resultado.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
