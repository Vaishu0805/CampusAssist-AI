from ollama import Client

client = Client(
    host="http://localhost:11434"
)

response = client.chat(
    model="llama3.2:1b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two sentences."
        }
    ]
)

print(response.message.content)