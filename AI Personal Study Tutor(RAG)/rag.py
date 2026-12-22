import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# 1. Embeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 2. ChromaDB

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="study_notes"
)


# 3. PDF ingestion function

def ingest_pdf(pdf_path):

    # 1. Generate unique document hash
    with open(pdf_path, "rb") as file:             # --> To avoid the duplicates of documents chunking
        file_hash = hashlib.sha256(file.read()).hexdigest()

    # 2. Get all existing chunks
    existing = vectorstore.get(
        include=["metadatas"]
    )

    # 3. Identify chunks belonging to the uploaded PDF
    matching_ids = []

    for chunk_id, metadata in zip(
        existing["ids"],
        existing["metadatas"]
    ):
        if metadata and metadata.get("document_id") == file_hash:
            matching_ids.append(chunk_id)

    # 4. Delete all chunks belonging to other PDFs
    old_ids = [
        chunk_id
        for chunk_id in existing["ids"]
        if chunk_id not in matching_ids
    ]

    if old_ids:
        vectorstore.delete(ids=old_ids)
        print(f"Deleted {len(old_ids)} old chunks.")

        # Delete previous PDF files from uploads folder
        upload_dir = Path("uploads")

        for pdf_file in upload_dir.glob("*.pdf"):
            if pdf_file.stem != file_hash:
                pdf_file.unlink()
                print(f"Deleted old PDF: {pdf_file.name}")

    # 5. If the uploaded PDF already exists, don't process again
    if matching_ids:

        print("This PDF is already uploaded.")

        return {
            "pages": len(set(
                m.get("page", 0)
                for m in existing["metadatas"]
                if m and m.get("document_id") == file_hash
            )),
            "chunks": len(matching_ids),
            "new_chunks": 0,
            "already_uploaded": True
        }

    # 6. Verify old chunks are deleted
    remaining = vectorstore.get()

    if remaining["ids"]:
        raise RuntimeError(
            "Old PDF chunks were not completely deleted."
        )

    # 7. Load new PDF
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    print(f"Total pages: {len(documents)}")

    # 8. Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text extracted from PDF.")

    print(f"Total chunks: {len(chunks)}")

    # 9. Add metadata
    for chunk in chunks:
        chunk.metadata["document_id"] = file_hash
        chunk.metadata["source"] = Path(pdf_path).name

    # 10. Generate unique chunk IDs
    chunk_ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    # 11. Store new PDF in ChromaDB
    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    print("New PDF successfully stored in ChromaDB!")

    return {
        "pages": len(documents),
        "chunks": len(chunks),
        "new_chunks": len(chunks),
        "already_uploaded": False
    }
