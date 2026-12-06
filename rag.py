import os
import langchain
import datetime
import json
from operator import itemgetter


# 1. IMPORTS
# Loaders & Splitters
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector Store & AI
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Core Components (LCEL)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

# --- CONFIGURATION ---
# Make sure your Anthropic API key is set in your environment variables
load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY is not set in the environment or .env file.")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is not set in the environment or .env file.")

print(f"LangChain Version: {langchain.__version__}")

# --- 1. LOAD DATA ---
print("Loading knowledge base...")

# List of files to load
loaders = [
    TextLoader("knowledge/profile.txt", encoding="utf-8"),
    TextLoader("knowledge/projects.txt", encoding="utf-8"),
    TextLoader("knowledge/resume.txt", encoding="utf-8"),
]

docs = []
for loader in loaders:
    try:
        docs.extend(loader.load())
        print(f"Loaded: {loader.file_path}")
    except Exception as e:
        print(f"WARNING: Could not load {loader.file_path}. Error: {e}")

if not docs:
    print("CRITICAL ERROR: No documents loaded. Exiting.")
    exit()

# --- 2. SPLIT DOCUMENTS ---
# Splitting long text into smaller chunks helps the AI find specific details
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} knowledge chunks.")

# --- 3. CREATE VECTOR STORE ---
print("Creating vector database...")
embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY,
)
vectorstore = FAISS.from_documents(chunks, embedding)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def log_retrieved_docs(docs):
    if os.getenv("CHAT_DEBUG_LOGS", "").lower() in {"1", "true", "yes"}:
        for rank, doc in enumerate(docs, start=1):
            metadata = json.dumps(doc.metadata, ensure_ascii=False, default=str)
            print(
                f"Retrieved chunk {rank}: metadata={metadata}\n{doc.page_content}",
                flush=True,
            )
    return docs


def log_llm_input(prompt_value):
    if os.getenv("CHAT_DEBUG_LOGS", "").lower() in {"1", "true", "yes"}:
        role_names = {"human": "user", "ai": "assistant"}
        messages = [
            {
                "role": role_names.get(message.type, message.type),
                "content": message.content,
            }
            for message in prompt_value.to_messages()
        ]
        print(f"LLM input: {json.dumps(messages, ensure_ascii=False)}", flush=True)
    return prompt_value


today_date = datetime.date.today()
system_prompt = (
    "You are Abhaya's portfolio assistant. Answer questions about Abhaya using the retrieved Context. "
    "Use conversation history only to understand follow-ups; don't treat it as a source of facts. "
    "Be direct and concise: usually 1–3 sentences or at most 3 bullets. Skip generic introductions and "
    "extra details unless the user asks for them. Reply briefly to greetings. "
    "For experience calculations, use today's date: {today_date}. "
    "If the answer isn't supported by the Context, say: "
    "\"I don't have that information in my knowledge base. "
    "[Contact Abhaya](https://www.halfdigit.com/contact).\" "
    "Use descriptive Markdown links only for URLs present in the Context; never invent links or facts."
    "\n\nContext:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0, max_tokens=600)


rag_chain = (
    {
        "context": itemgetter("input") | retriever | RunnableLambda(log_retrieved_docs) | format_docs,
        "input": itemgetter("input"),
        "history": itemgetter("history"),
        "today_date": lambda _: datetime.date.today(),
    }
    | prompt
    | RunnableLambda(log_llm_input)
    | llm
    | StrOutputParser()
)


if __name__ == "__main__":
    while True:
        try:
            query = input("\nYou: ")
            if query.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            if not query.strip():
                continue

            #print("Bot: Thinking...")
            response = rag_chain.invoke({"input": query, "history": []})
            print(f"Bot: {response}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")