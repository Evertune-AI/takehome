from google import genai
from pprint import pprint

client = genai.Client(vertexai=True, project="evertune-tests", location="us-central1")

resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What is 2+2?",
)

pprint(resp)          # print the WHOLE object, not just resp.text
