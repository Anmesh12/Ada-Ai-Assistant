# Ada AI Assistant

**Ada** is a sweet, playful generative-AI assistant. The original Veronica concept is now being developed as Ada.

## Personality
- Sweet, friendly and playful
- Natural conversational style
- Hindi + English (Hinglish) support
- Helpful for study, coding, planning and creative work
- Provider-agnostic model interface for different LLM backends

## Project structure

```text
veronica/
  __init__.py
  core.py
```

The internal package name remains `veronica` for now to preserve the original project work, while the user-facing assistant is **Ada**.

## Example

```python
from veronica import Ada

def my_model(messages):
    return "Hi! I'm Ada ✨"

ada = Ada(my_model)
print(ada.chat("Help me study physics."))
```

## Roadmap
- [ ] Local LLM backend
- [ ] Training/fine-tuning pipeline
- [ ] Tokenizer and dataset tooling
- [ ] Voice input/output
- [ ] Long-term memory
- [ ] Web/API interface
- [ ] Android client
