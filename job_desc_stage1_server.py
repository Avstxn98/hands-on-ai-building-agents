import os

import mcp
from dotenv import load_dotenv
from fastmcp import FastMCP

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings

# ----
# Set Up the server
# ----


load_dotenv()

desc_params = FastMCP("CV_checker")

job_desc_filename = "jobdesc.pdf"
pdf_full_path = os.path.abspath(os.path.join(
    os.path.dirname(__file__), job_desc_filename))

# Load and split the PDF document
loader = PyPDFLoader(pdf_full_path)
desc_documents = loader.load_and_split()


# Create embeddings
desc_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create In memory vector store
desc_vector_store = InMemoryVectorStore.from_documents(
    desc_documents, desc_embeddings)



@mcp.Tool
def query_policies(query: str):
    """Query the job decsription document and compare with the cv sent. Try not to get an exact match, but look for
    transferrable skills, job history and history to match the job description."""

    # Perform a similarity search in the vector store
    results = desc_vector_store.similarity_search(query, k=3)
    return results

# -----------------------------------------------------------------------
# Setup the MCP prompt to dynamically generate the prompt for the LLM
# using the input query.
# -----------------------------------------------------------------------


@mcp.prompt()
def get_llm_prompt(query: str) -> str:
    """Generates  a prompt for the LLM to use to answer the query"""

    return f"""
    You are a helpful HR assistant. Answer the following query about HR policies
    by only using the tools provided to you. Do not make up any information.

    Query: {query}
    """

if __name__ == "__main__":
    desc_params.run(transport="stdio")
