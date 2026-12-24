CONTEXT=4096
LIMIT=2048
class ChatInput(ValueError):
    pass

class Engine:
    def prepare(self, payload):
        try:
            messages = payload["messages"]
            steps = payload.get("max_tokens", 1024)
        except (KeyError, TypeError, AttributeError):
            raise ChatInput("Falta el mensaje")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 65 or len(messages) % 2 == 0:
            raise ChatInput("La conversación debe terminar con un mensaje tuyo")
        if type(steps) is not int or not 1 <= steps <= LIMIT:
            raise ChatInput(f"El límite de respuesta debe estar entre 1 y {LIMIT}")
        parts = []
        for i, x in enumerate(messages):
            role = "user" if i % 2 == 0 else "assistant"
            if not isinstance(x, dict) or x.get("role") != role:
                raise ChatInput("Orden de mensajes inválido")
            s = x.get("content")
            if not isinstance(s, str) or not 1 <= len(s.strip()) <= 32768:
                raise ChatInput("Escribe un mensaje de entre 1 y 32.768 caracteres")
            s = s.strip()
            if any(marker and marker in s for marker in self.forbidden):
                raise ChatInput("El mensaje contiene marcas internas del modelo")
            parts.append("<|turn>" + ("user" if role == "user" else "model") +
                         "\n" + s + "<turn|>\n")
        if getattr(self,"validate_only",False):return messages,steps
        omitted = 0
        while True:
            ids = self.tokenizer.encode("<bos>" + "".join(parts) + "<|turn>model\n",
                                        add_special_tokens=False).ids
            if len(ids) <= CONTEXT:
                return ids, steps, omitted
            if len(parts) == 1:
                raise ChatInput(f"El mensaje ocupa {len(ids)} tokens con la plantilla; el límite es {CONTEXT}. Acórtalo.")
            parts = parts[2:]
            omitted += 1
