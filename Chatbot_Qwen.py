import os
import warnings
import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline

# Suppress warnings for a cleaner terminal output
warnings.filterwarnings("ignore")

def main():
    # Hardcode the Hugging Face API token
    os.environ["HF_TOKEN"] = ""

    print("Initializing components...")

    # 1. Set up the Embedding Model
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 2. Create or Load the Vector Database
    persist_directory = "chroma_db"

    if not os.path.exists(persist_directory):
        print("Creating vector database from unique_products.csv...")
        df = pd.read_csv('unique_products.csv', encoding='utf-8')
        
        docs = []
        for index, row in df.iterrows():
            content = f"Product: {row['title']} | Price: {row['price']}"
            docs.append(Document(page_content=content))

        vectorstore = Chroma.from_documents(
            documents=docs, 
            embedding=embeddings, 
            persist_directory=persist_directory
        )
        print("Database saved successfully!")
    else:
        print("Loading existing vector database from disk...")
        vectorstore = Chroma(
            persist_directory=persist_directory, 
            embedding_function=embeddings
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # 3. Set up the Generation Model
    model_id = "Qwen/Qwen2.5-0.5B-Instruct" 
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)

    # Cleaned pipeline: fixed max_length, added pad/eos tokens, removed repetition penalty
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=200,
        max_length=None, # Fixes the token length warning
        do_sample=False, 
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id, # Tells the model how to properly pad
        eos_token_id=tokenizer.eos_token_id  # Tells the model exactly when to stop talking
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    # 4. Build the Prompt and the RAG Chain
    # We use Qwen's exact required ChatML syntax to prevent it from autocompleting your prompts.
    template = """<|im_start|>system
You are a highly precise assistant for a telecom product store. 
Answer the user's question based ONLY on the provided Context. 
List the exact products and prices found in the Context. 
Do not make up any products, prices, or chatty text. Do not use emojis.
If you cannot find the answer in the Context, say 'I cannot find that in my catalog.'

Context:
{context}<|im_end|>
<|im_start|>user
{input}<|im_end|>
<|im_start|>assistant
"""

    prompt = PromptTemplate(
        template=template, 
        input_variables=["context", "input"]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 5. Start the Chat Loop
    print("\n==================================================")
    print("Chatbot is ready! Ask me about the products.")
    print("Type 'quit' or 'exit' to stop.")
    print("==================================================\n")

    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit']:
            print("Chatbot shutting down. Goodbye!")
            break
            
        # Pass the user's question into the RAG chain
        response = rag_chain.invoke({"input": user_input})
        
        # Print the final answer, stripping out extra spaces
        print(f"\nBot: {response['answer'].strip()}\n")

if __name__ == "__main__":
    main()