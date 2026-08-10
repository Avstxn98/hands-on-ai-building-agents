from langchain_mcp_adapters.prompts import load_mcp_prompt
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import AIMessage

import asyncio
import os
from dotenv import load_dotenv

# Load .env data
load_dotenv()
endpoint = os.getenv("ENDPOINT_URL")
deployment = os.getenv("DEPLOYMENT_NAME")
subscription_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version = os.getenv("API_VERSION")

model = AzureChatOpenAI(azure_endpoint=endpoint,
                        api_key=subscription_key,
                        api_version=api_version,
                        deployment_name=deployment, )


async def run_cv_compare(prompt: str) -> str:
    # Make sure the right path to the server file is passed.
    cv_mcp_server_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__),
                     "jobdesc.py"))
    print("HR MCP server path: ", cv_mcp_server_path)

    # Create the server parameters for the MCP server
    server_params = StdioServerParameters(
        command="python",
        args=[cv_mcp_server_path],
    )

    # Create a client session to connect to the MCP server
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            print("initializing session")
            await session.initialize()
            print("\nloading tools & prompt")
            cv_job_desc_tools = await load_mcp_tools(session)
            cv_job_desc_promt = await load_mcp_prompt(session,
                                                      "get_llm_prompt",
                                                      arguments={"query": prompt})

            print("\nTools loaded :", cv_job_desc_tools[0].name)
            print("\nPrompt loaded :", cv_job_desc_promt)

            print("\nCreating agent")
            agent = create_react_agent(model, cv_job_desc_tools)

            print("\nAnswering prompt : ", prompt)
            agent_response = await agent.ainvoke(
                {"messages": cv_job_desc_promt})

            return agent_response["messages"][-1].content

    return "Error"


if __name__ == "__main__":
    # Run the HR policy agent with a sample query
    print("\nRunning HR Policy Agent...")
    response = asyncio.run(
        run_cv_compare("Does the cv fit the job description?"))

    print("\nResponse: ", response)
