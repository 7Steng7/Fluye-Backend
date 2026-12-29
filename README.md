# Fluye

**Un tutor de inglés con el que se conversa en voz alta, y que funciona completo en tu propio computador.**

Tú hablas, Fluye escucha y te responde con voz natural, como en una llamada. Si te equivocas, repite la forma correcta dentro de la conversación, sin cortarte. Mientras tanto analiza tu pronunciación para señalar qué sonidos conviene practicar.

![Diseño de la pantalla de práctica](docs/practicar.png)

*Diseño de la pantalla principal.* **[Recorrer la demo](https://7steng7.github.io/Fluye-Frontend/)**, con datos de ejemplo.

## El problema

Practicar conversación exige un tutor o un compañero, con horario y costo. Muchas aplicaciones dan poca ayuda con la pronunciación y envían la voz de quien practica a servidores de terceros.

Fluye está pensado para practicar a cualquier hora, sin pagar por minuto y sin que la voz salga del equipo.

## Qué hace hoy

- **Conversa en tiempo real.** Detecta cuándo terminas de hablar, y si lo interrumpes, se calla y te escucha.
- **Te da tiempo para pensar.** Si tu frase suena sin terminar, espera más según tu nivel, o lo que tú elijas.
- **Se adapta.** Se puede elegir el nivel, los temas y la voz del tutor.
- **Corrige con naturalidad.** Usa la forma correcta en su respuesta, en vez de detener la charla para explicar una regla. Al terminar, muestra tus frases corregidas por escrito.
- **Analiza la pronunciación.** Compara los sonidos que dijiste con los que se esperaban, con atención a los errores típicos de quienes hablan español.
- **Recuerda.** Guarda cada sesión para consultar después la conversación y los sonidos por mejorar.
- **Cuida la privacidad.** No usa servicios de inteligencia artificial en la nube, y no guarda las grabaciones de voz a menos que lo actives.

## Estado del proyecto

En desarrollo. Este repositorio contiene el motor (el backend), que ya funciona: se puede conversar con él desde una página de prueba. La interfaz está en [otro repositorio](https://github.com/7Steng7/Fluye-Frontend).

| Parte | Estado |
| --- | --- |
| Conversación por voz en tiempo real | Funciona |
| Historial, progreso y ajustes | Funciona |
| Análisis de pronunciación | Primera versión: marca poco para no dar falsas alarmas y todavía deja pasar muchos errores |
| Interfaz | Primera versión lista, en [Fluye-Frontend](https://github.com/7Steng7/Fluye-Frontend) |
| Instalación sencilla | Pendiente |

## El reto

Escuchar, entender, pensar y hablar requiere varios modelos de inteligencia artificial. Lo habitual es usar servidores en la nube; aquí todos comparten un solo computador con una tarjeta gráfica de 8 GB.

- **Responde en 1,4 a 2 segundos**, según la prueba. La meta es bajar de 1,5 de forma constante.
- **Conversación estable:** 66 turnos seguidos, durante 12 minutos, sin dejar ninguno sin respuesta. Se probó con una voz sintética.
- **Decisiones con datos:** cada modelo se eligió comparando alternativas en el mismo equipo.

## Tecnología

- **Motor:** Python, FastAPI y Pipecat
- **Inteligencia artificial local:** Whisper (escucha), Qwen (conversa), Kokoro (habla) y Wav2Vec2 (pronunciación)
- **Datos:** SQLite
- **Interfaz:** React y TypeScript
- **Próximo paso:** instalación con Docker

## Probarlo

[Instalación paso a paso](docs/instalacion.md). Necesita Windows y una tarjeta gráfica NVIDIA de 8 GB.

---

Hecho por Sebastian Moreno · [stengdeveloper.online](https://stengdeveloper.online)
