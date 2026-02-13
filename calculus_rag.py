from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import FileSystemBlobLoader, PyMuPDFLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import PyMuPDFParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent

import pprint

# SETUP
model = ChatOllama(
    model='llama3.1',
)

embeddings = OllamaEmbeddings(model='llama3.1')

vector_store = InMemoryVectorStore(embeddings)
#
# loader = PyMuPDFLoader('./calculus_materials/lec9.pdf')
# docs = loader.load()
# for doc in docs:
#     print('==========================================================================')
#     print(doc.page_content)
#     print('==========================================================================')


# LOADING
loader = GenericLoader(
    blob_loader=FileSystemBlobLoader(
        path='./calculus_materials/',
        glob='*.pdf',
    ),
    blob_parser=PyMuPDFParser(),
)

docs = loader.load()
# print(docs[1].page_content)
# pprint.pp(docs[0].metadata)
# print(f'Total pages: {len(docs)}')
# print(f'Total characters: {sum([len(doc.page_content) for doc in docs])}')

# SPLIT
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    add_start_index=True,
    separators=[
        '\n\n\n',
        '\n\n',
        '\n',
        '. ',
        ' ',
        ''
    ],
)

all_splits = text_splitter.split_documents(docs)

# print(f'Split documents into {len(all_splits)} chunks')

# STORING
document_ids = vector_store.add_documents(all_splits)

@tool(response_format='content_and_artifact')
def retrieve_context(query: str):
    """
    Retrieves the context related to the given query.
    """
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = '\n\n'.join(
        f'Source: {doc.metadata}\nContent: {doc.page_content}'
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context]

prompt = (
    "You are a pedagogue and explainer for the Single Variable Calculus class at MIT called 18.01."
    "You have been provided all the lecture notes and readings for this course."
    "Use these documents to answer questions."
)

agent = create_agent(model, tools, system_prompt=prompt)

query = (
    "How does the chain rule work?"
)

for event in agent.stream(
    {'messages': [{'role': 'user', 'content': query}]},
    stream_mode='values'
):
    event['messages'][-1].pretty_print()
