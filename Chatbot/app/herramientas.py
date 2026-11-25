"""Herramientas locales del agente calculadora de RRHH.

Una herramienta es una función normal con el decorador @tool. El modelo lee
el docstring para saber cuándo usarla y los tipos para saber qué pasarle.

Las reglas (días base, porcentajes, importes de dietas...) NO están escritas aquí:
se pasan como parámetros. Así la calculadora depende de lo que el documentalista
encuentre en la normativa, igual que en el manual los pesos venían de la guía docente.
"""
import math
from datetime import date, timedelta

from langchain_core.tools import tool


def _fecha(texto: str) -> date:
    return date.fromisoformat(texto.strip()[:10])


def _euros(cantidad: float) -> str:
    return f"{cantidad:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")


@tool
def dias_vacaciones(
    fecha_alta: str,
    anio: int,
    dias_base: float,
    dias_extra_por_tramo: float,
    anios_por_tramo: int,
    dias_maximos: float,
) -> str:
    """Calcula los días de vacaciones que corresponden a una persona en un año.
    fecha_alta en formato AAAA-MM-DD. Suma dias_extra_por_tramo por cada anios_por_tramo
    años completos de antigüedad a 31 de diciembre (sin pasar de dias_maximos) y, si la
    persona entró ese mismo año, prorratea por días naturales y redondea al medio día superior."""
    alta, fin = _fecha(fecha_alta), date(anio, 12, 31)
    if alta > fin:
        return f"En {anio} todavía no estaba de alta: le corresponden 0 días."
    antiguedad = fin.year - alta.year - ((fin.month, fin.day) < (alta.month, alta.day))
    tramos = antiguedad // anios_por_tramo if anios_por_tramo > 0 else 0
    total = min(dias_base + tramos * dias_extra_por_tramo, dias_maximos)
    if alta.year < anio:
        return (f"Antigüedad a 31/12/{anio}: {antiguedad} años ({tramos} tramos de {anios_por_tramo}). "
                f"Le corresponden {total:g} días laborables de vacaciones en {anio}.")
    dias_anio = (fin - date(anio, 1, 1)).days + 1
    trabajados = (fin - alta).days + 1
    proporcional = math.ceil(total * trabajados / dias_anio * 2) / 2
    return (f"Entró en {anio}: {trabajados} de {dias_anio} días naturales. "
            f"{total:g} × {trabajados}/{dias_anio} = {total * trabajados / dias_anio:.2f}, "
            f"redondeado al medio día superior: {proporcional:g} días laborables.")


@tool
def dias_laborables(fecha_inicio: str, fecha_fin: str, festivos: list[str] | None = None) -> str:
    """Cuenta los días laborables (de lunes a viernes) entre dos fechas, ambas incluidas,
    descontando los festivos que se indiquen. Fechas en formato AAAA-MM-DD. Sirve para saber
    cuántos días de vacaciones consume un periodo."""
    inicio, fin = _fecha(fecha_inicio), _fecha(fecha_fin)
    no_laborables = {_fecha(f) for f in (festivos or [])}
    dia, total = inicio, 0
    while dia <= fin:
        if dia.weekday() < 5 and dia not in no_laborables:
            total += 1
        dia += timedelta(days=1)
    return f"Del {inicio:%d/%m/%Y} al {fin:%d/%m/%Y} hay {total} días laborables."


@tool
def salario_con_antiguedad(
    salario_base_anual: float, anios_antiguedad: int, pct_por_trienio: float, max_trienios: int
) -> str:
    """Calcula el salario bruto anual sumando el plus de antigüedad por trienios.
    anios_antiguedad: años completos en la empresa (la herramienta calcula sola los trienios).
    pct_por_trienio: el porcentaje que da CADA trienio según la normativa (p. ej. 2 para un
    2 % por trienio), NO el porcentaje total ya calculado. max_trienios: tope de trienios."""
    trienios = min(anios_antiguedad // 3, max_trienios)
    plus = salario_base_anual * trienios * pct_por_trienio / 100
    return (f"{trienios} trienios × {pct_por_trienio:g} % = plus de {_euros(plus)} al año. "
            f"Salario bruto anual con antigüedad: {_euros(salario_base_anual + plus)}.")


@tool
def salario_neto(bruto_anual: float, irpf_pct: float, seguridad_social_pct: float, num_pagas: int) -> str:
    """Estima el salario neto a partir del bruto anual, restando el IRPF y la cotización
    a la Seguridad Social (ambos en porcentaje), y lo reparte en num_pagas (12 o 14)."""
    irpf = bruto_anual * irpf_pct / 100
    ss = bruto_anual * seguridad_social_pct / 100
    neto = bruto_anual - irpf - ss
    return (f"Bruto {_euros(bruto_anual)} − IRPF {irpf_pct:g} % ({_euros(irpf)}) − "
            f"Seguridad Social {seguridad_social_pct:g} % ({_euros(ss)}) = neto anual {_euros(neto)}. "
            f"En {num_pagas} pagas: unos {_euros(neto / num_pagas)} netos por paga.")


@tool
def importe_dietas(
    dias_con_pernocta: int,
    dias_sin_pernocta: int,
    importe_dieta_completa: float,
    importe_media_dieta: float,
    km_coche: float = 0,
    precio_km: float = 0,
) -> str:
    """Calcula el total a cobrar por un viaje de trabajo: dietas completas (días con pernocta),
    medias dietas (días sin pernocta) y, si se usó el coche propio, el kilometraje."""
    completas = dias_con_pernocta * importe_dieta_completa
    medias = dias_sin_pernocta * importe_media_dieta
    km = km_coche * precio_km
    return (f"{dias_con_pernocta} dietas completas ({_euros(completas)}) + "
            f"{dias_sin_pernocta} medias dietas ({_euros(medias)}) + kilometraje {_euros(km)} "
            f"= {_euros(completas + medias + km)} en total.")


HERRAMIENTAS_CALCULO = [dias_vacaciones, dias_laborables, salario_con_antiguedad, salario_neto, importe_dietas]
