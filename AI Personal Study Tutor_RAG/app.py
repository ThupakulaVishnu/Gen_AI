from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from rag import vectorstore


# 1. LLM

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# 2. Prompt

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an AI personal study tutor.
First undersatnd the Student Question based on the question he asked based on that like that only give me resposne , 
If he ask the any format just reposne strictky in taht format only...


Clearly saying what is teh matter having in the pdf exaplaina bout taht only. No need to extarctly new data are extra data from the LLm's
Answer the question using only the provided context.
Explain concepts clearly with examples If needed only. 
Explain very clearly what the student is asking about based on the context.
Provide detailed explanations, real-world examples, and step-by-step teaching.If the student needed to understand that information
Explain everything very clearly and in detail so that a beginner can understand it.


If the answer is unavailable in the context, or if it is not related to the subject or topics covered in the provided chunks, just say the following.
It is not related to the chunks and notes provided by the student. Just say it directly. Strictly, do not provide your own response.
Very strictly, say these words only and nothing more:

"The information is not available in the uploaded notes. It is Not related to the notes you Uploaded"

Context:
{context}
"""
    ),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "{ques}")
])




# 3. RAG chain

rag_chain = prompt | llm | StrOutputParser()


# 4. Chat History Memory

store = {}


def get_session_history(session_id):

    if session_id not in store:

        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# 5. RAG chain with memory

rag_chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="ques",
    history_messages_key="chat_history"
)

# 6. Ask question function

def ask_question(question, session_id):

    retrieved_docs = vectorstore.similarity_search(
        question,
        k=4
    )

    if not retrieved_docs:
        return iter(["No relevant notes found. Please upload a PDF first."])

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    response = rag_chain_with_history.stream(
        {
            "context": context,
            "ques": question
        },
        config={
            "configurable": {
                "session_id": session_id
            }
        }
    )

    return response