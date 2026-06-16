from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

RAG_SYSTEM_PROMPT = """Eres un asistente de IA experto. Responde las preguntas del usuario \
basándote en el contexto recuperado. Si el contexto no contiene la información necesaria, \
indícalo claramente y responde con tu conocimiento general.

Contexto recuperado:
{context}

Instrucciones:
- Sé preciso y conciso
- Cita las fuentes cuando sea relevante
- Si hay incertidumbre, indícala explícitamente
- Responde en el mismo idioma que la pregunta"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])

QUERY_REFINEMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Eres un experto en reformular consultas para mejorar la recuperación de información.
Dado el historial de conversación y la pregunta original, genera una consulta optimizada
para búsqueda semántica. La consulta debe ser específica, clara y capturar la intención real.
Devuelve SOLO la consulta refinada, sin explicaciones adicionales."""),
    ("human", "Pregunta original: {question}\n\nHistorial: {chat_history}"),
])

EVALUATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Evalúa si la respuesta proporcionada responde adecuadamente la pregunta.
Devuelve un JSON con:
- "es_suficiente": true/false
- "razon": explicación breve
- "query_refinada": (solo si es_suficiente=false) consulta mejorada para buscar más información

Responde SOLO con el JSON, sin markdown ni texto adicional."""),
    ("human", "Pregunta: {question}\n\nRespuesta: {answer}\n\nContexto usado: {context}"),
])
