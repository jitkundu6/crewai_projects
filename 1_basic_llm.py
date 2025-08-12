from dotenv import load_dotenv
from crewai import LLM


load_dotenv()

# Initialize the LLM with Azure OpenAI model
llm = LLM(
    model="azure/gpt-4.1",
    temperature=0.2,
    max_tokens=1000,
)

    
if __name__ == "__main__":
    print("Basic crewai-project!")
    response = llm.call("Who are you?")
    print(response)
