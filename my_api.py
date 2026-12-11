import os

from dotenv import load_dotenv

"This script loads environment variables from a .env file and retrieves the value of the OPENAI_API_KEY variable."
load_dotenv()  # Load environment variables from .env file

api_key = os.getenv("OPENAI_API_KEY")
print(f"OPENAI_API_KEY: {api_key}")