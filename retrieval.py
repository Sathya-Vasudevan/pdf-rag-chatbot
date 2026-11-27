
import chromadb
from sentence_transformers import SentenceTransformer
from answer_generator import generate_answer


def main():

    try:
        # Step 1: Load embedding model
        print("Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # Step 2: Connect to ChromaDB
        client = chromadb.PersistentClient(path="./chroma_db")

        # Step 3: Access collection
        try:
            collection = client.get_collection(
                name="uploaded_pdf"
            )
        except Exception:
            print("Error: Uploaded PDF collection not found.")
            return

        # Step 4: Ask question
        question = input("\nAsk a question about the PDF: ").strip()

        if not question:
            print("Error: Please enter a valid question.")
            return

        # Step 5: Generate question embedding
        question_embedding = model.encode([question])

        # Step 6: Search for top 3 relevant chunks
        results = collection.query(
            query_embeddings=question_embedding.tolist(),
            n_results=min(3, collection.count()),
            include=["documents", "metadatas"]
        )

        # Step 7: Check search results
        documents = results.get("documents")
        metadatas = results.get("metadatas")

        if not documents or not documents[0]:
            print("No relevant information found in the PDF.")
            return

        # Step 8: Combine retrieved chunks
        context = "\n".join(documents[0])

        # Step 9: Generate answer
        print("\nGenerating answer...\n")

        answer = generate_answer(question, context)

        # Step 10: Display answer
        print("AI Generated Answer:")
        print("----------------------")
        print(answer)

        # Step 11: Display source page numbers
        print("\nSource References:")
        print("----------------------")

        for index, metadata in enumerate(metadatas[0]):
            print(f"Source {index + 1}: Page {metadata['page']}")

    except KeyboardInterrupt:
        print("\nApplication stopped by user.")

    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
