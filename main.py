import os
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import CharacterTextSplitter
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage, AIMessage
from langchain import LLMChain
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.tools import Tool
from langchain.agents import AgentType, initialize_agent, load_tools
from langchain.chat_models import ChatOpenAI

def create_rag_chain(folder_name):
  files = os.listdir(folder_name)

  docs = []
  for file in files:
    if file.endswith('.pdf'):
      pages = PyMuPDFLoader(f'{folder_name}/{file}').load()
      docs.extend(pages)
    elif file.endswith('.docx'):
      pages = Docx2txtLoader(f'{folder_name}/{file}').load()
      docs.extend(pages)

  text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=50,
    separator='\n'
    )

  splitted_text = text_splitter.split_documents(docs)

  embedding = OpenAIEmbeddings()

  db = Chroma.from_documents(splitted_text, embedding)

  retriever = db.as_retriever()

  question_generator_template = '会話履歴と最新の入力をもとに、会話履歴なしでも理解できる独立した入力テキストを生成してください。'

  question_generator_prompt = ChatPromptTemplate.from_messages(

      [

          ('system', question_generator_template),

          MessagesPlaceholder('chat_history'),

          ('human', '{input}'),

      ]

  )

  llm = ChatOpenAI(model_name='gpt-4o-mini', temperature=0.5)

  history_aware_retriever = create_history_aware_retriever(

      llm, retriever, question_generator_prompt

  )

  question_answer_template = """

  あなたは優秀な質問応答アシスタントです。以下のcontextを使用して質問に答えてください。

  また答えが分からない場合は、無理に答えようとせず「分からない」という旨を答えてください。"

  {context}

  """

  question_answer_prompt = ChatPromptTemplate.from_messages(

      [

          ('system', question_answer_template),

          MessagesPlaceholder('chat_history'),

          ('human', '{input}'),

      ]

  )

  question_answer_chain = create_stuff_documents_chain(llm, question_answer_prompt)
  rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

  return rag_chain

healthX_doc_chain = create_rag_chain('data1')

employment_doc_chain = create_rag_chain('data2')

healthX_doc_chain_chat_history = []
employment_doc_chain_chat_history = []

def run_healthX_doc_chain(param):

    ai_msg = healthX_doc_chain.invoke({"input": param, "chat_history": healthX_doc_chain_chat_history})

    healthX_doc_chain_chat_history.extend([HumanMessage(content=param), AIMessage(content=ai_msg["answer"])])

    return ai_msg["answer"]

def run_employment_doc_chain(param):

    ai_msg = employment_doc_chain.invoke({"input": param, "chat_history": employment_doc_chain_chat_history})

    employment_doc_chain_chat_history.extend([HumanMessage(content=param), AIMessage(content=ai_msg["answer"])])

    return ai_msg["answer"]

healthX_doc_tool = Tool.from_function(

    func=run_healthX_doc_chain,

    name='自社サービス「HealthX」に関する情報を参照するTool',

    description='自社サービス「HealthX」に関する情報を参照したい場合に使う（例：「HealthXの特徴」、「HealthXの料金」）'

)

employment_doc_tool = Tool.from_function(

    func=run_employment_doc_chain,

    name='雇用に関する一般的なデータの情報を参照するTool',

    description='雇用に関するデータを確認したい時に使う'

)

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.5)

tools = [healthX_doc_tool, employment_doc_tool]

agent_executor = initialize_agent(

    llm=llm,

    tools=tools,

    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,

    verbose=True

)

# query_1 = ""

# agent_executor.run(query_1)

# query_2 = "働き方改革の基本的な考え方を教えてください"

# agent_executor.run(query_2)