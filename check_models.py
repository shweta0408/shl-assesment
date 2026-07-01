import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

# Configure the API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("Here are the text models your API key has access to:")
print("-" * 50)

# List all models that support text generation
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)
