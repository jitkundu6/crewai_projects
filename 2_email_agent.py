from dotenv import load_dotenv
from crewai import LLM

from crewai import Agent, Task, Crew


load_dotenv()

# Initialize the LLM with Azure OpenAI model
llm = LLM(
    model="azure/gpt-4.1",
    temperature=0.2,
    max_tokens=1000,
)

email_agent = Agent(
    role="Email_Agent",
    goal="Rewrite emails in a professional tone",
    backstory="""You are a highly skilled email assistant.
    Your task is to take rough emails and rewrite them in a more professional tone.
    You should also expand any abbreviations used in the email.
    You are expected to maintain the original intent and meaning of the email while improving its clarity and professionalism.
    """,
    tools=[],
    llm=llm,
    verbose=True
)

original_email = """
    Hello, 
    I hope this email finds you well. 
    I wanted to reach out to discuss our upcoming project and see if we could schedule a meeting to go over the details. 
    Please let me know your availability. 
    Best regards, 
    John Doe
"""

email_task = Task(
    name="Read and respond to email",
    description=f"""Take the following rough email and rewrite it in a more professional tone.
        expand abbreviations:
        '''
        {original_email}
        '''
    """,
    agent=email_agent,
    expected_output="A professional write-up of the email.",
)

crew = Crew(
    name="Email_Crew",
    agents=[email_agent],
    tasks=[email_task],
    verbose=True,
)

    
if __name__ == "__main__":
    print("Basic Email Agent!")
    result = crew.kickoff()
    print("Email Task Result:\n\n", result)
