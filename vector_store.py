
import chromadb


def store_embeddings(chunks, embeddings, page_numbers):

    # Connect to ChromaDB
    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Delete previous uploaded PDF collection
    try:
        client.delete_collection(name="uploaded_pdf")
    except Exception:
        pass

    # Create a new collection
    collection = client.create_collection(
        name="uploaded_pdf"
    )

    # Store chunks, embeddings and page numbers
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],

        documents=chunks,

        embeddings=embeddings.tolist(),

        metadatas=[
            {"page": page}
            for page in page_numbers
        ]
    )

    return collection


if __name__ == "__main__":

    from pdf_processor import extract_pages
    from embeddings import generate_embeddings
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")

    pages = extract_pages("data/sample.pdf")

    chunks, embeddings, page_numbers = generate_embeddings(
        pages,
        model
    )

    collection = store_embeddings(
        chunks,
        embeddings,
        page_numbers
    )

    print("ChromaDB Storage Successful!")
    print("--------------------------------")

    print("Total documents stored:", collection.count())
